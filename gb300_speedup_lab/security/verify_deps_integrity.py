#!/usr/bin/env python3
"""Zero-external-dep Python/ML Supply-Chain Integrity Verifier & Static AST Scanner.

Capabilities:
  1. Verifies PEP 376 ``dist-info/RECORD`` SHA-256 digests and sizes for every file in active
     Python ``site-packages`` (including ``.pth``-chained environments and overlay dirs such as
     ``/dev/shm/gb300_pydeps``), catching tampered ``.py``/``.so`` files, missing files, unhashed
     code entries, path-traversal records, orphan injected files, and unexpected ``direct_url.json``.
  2. Pins and verifies environment state against ``env_integrity_manifest.json`` (including each
     package's ``RECORD`` SHA-256 digest itself, defeating dual ``.py`` + ``RECORD`` tampering).
  3. Enforces a fail-closed ``.pth`` / ``sitecustomize.py`` / ``usercustomize.py`` allowlist that
     immediately rejects unexpected executable ``import ...`` hooks (the ``litellm``/``ultralytics``
     supply-chain attack vector).
  4. Runs a static AST & shell supply-chain scanner (``--scan-repo``) enforcing zero unsafe
     deserialization (``torch.load`` without ``weights_only=True``, ``pickle``/``dill``/
     ``cloudpickle``/``marshal``/``shelve``/``joblib``, ``np.load(..., allow_pickle=True)``,
     ``yaml.load`` without ``SafeLoader``), zero ``trust_remote_code=True``, zero unpinned
     HuggingFace downloads, zero runtime ``pip``/``uv``/``torch.hub`` remote code pulls, zero
     ``subprocess(..., shell=True)``, and zero bare ``eval``/``exec``.
  5. Generates hash-pinned, wheel-only ``requirements-gb300-locked.txt`` directly from
     ``b300_400m_scratch/uv.lock`` using stdlib ``tomllib`` (zero network calls).

100% CPU-only, stdlib-only, read-only on inspected environments, never reads/logs secrets.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import site
import stat
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = 1

SECURITY_DIR = Path(__file__).resolve().parent
LAB_ROOT = SECURITY_DIR.parent
REPO_ROOT = LAB_ROOT.parent
DEFAULT_MANIFEST_PATH = SECURITY_DIR / "env_integrity_manifest.json"
DEFAULT_LOCKFILE_PATH = SECURITY_DIR / "requirements-gb300-locked.txt"
DEFAULT_UV_LOCK_PATH = REPO_ROOT / "b300_400m_scratch" / "uv.lock"
DEFAULT_SCAN_DIRS = [
    REPO_ROOT / "gb300_speedup_lab",
    REPO_ROOT / "gb300_frontier_archs",
]
DEFAULT_EXTRA_SITE_DIRS = [
    Path("/dev/shm/gb300_pydeps"),
]

SEVERITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "INFO": 3}

CODE_EXTENSIONS = (".py", ".so", ".pyd", ".pth", ".dll", ".dylib")
CUSTOMIZE_FILENAMES = ("sitecustomize.py", "usercustomize.py")
HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
NORMALIZE_PKG_RE = re.compile(r"[-_.]+")
ALLOW_COMMENT_RE = re.compile(r"#\s*supply-chain:\s*allow\(([^)]+)\)")

# Directories ignored during repository scans.
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
}

# Known dangerous deserializers: (canonical_module, func_name).
UNSAFE_DESER_CALLS: set[tuple[str, str]] = {
    ("pickle", "load"),
    ("pickle", "loads"),
    ("pickle", "Unpickler"),
    ("_pickle", "load"),
    ("_pickle", "loads"),
    ("_pickle", "Unpickler"),
    ("cPickle", "load"),
    ("cPickle", "loads"),
    ("cPickle", "Unpickler"),
    ("dill", "load"),
    ("dill", "loads"),
    ("dill", "Unpickler"),
    ("cloudpickle", "load"),
    ("cloudpickle", "loads"),
    ("shelve", "open"),
    ("marshal", "load"),
    ("marshal", "loads"),
    ("joblib", "load"),
    ("torch.package", "PackageImporter"),
}

HF_DOWNLOAD_METHODS = {
    "from_pretrained",
    "hf_hub_download",
    "snapshot_download",
    "load_dataset",
}

REMOTE_CODE_FETCH_CALLS: set[tuple[str, str]] = {
    ("torch.hub", "load"),
    ("torch.hub", "load_state_dict_from_url"),
    ("torch.hub", "download_url_to_file"),
    ("urllib.request", "urlretrieve"),
}

SAFE_YAML_LOADERS = {"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"}

PIP_INSTALL_CMD_RE = re.compile(r"\b(?:(?:pip3?|uv\s+pip)\s+install|uv\s+add)\b")
SAFE_INSTALL_FLAGS_RE = re.compile(r"(?:--require-hashes|--offline|--locked|--frozen)")
SHELL_CURL_PIPE_RE = re.compile(r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:env\s+)?(?:ba|da|z|k)?sh\b")
SHELL_LD_PRELOAD_RE = re.compile(r"(?:^|[;&\s])(?:export\s+)?LD_PRELOAD=")
SHELL_PYTHONPATH_TRAILING_RE = re.compile(r'PYTHONPATH=[^#\n]*:\$\{PYTHONPATH:-\}"')
SHELL_TMP_LOCK_RE = re.compile(r"/tmp/[A-Za-z0-9_.-]+\.lock\b")


@dataclass
class Finding:
    severity: str
    category: str
    location: str
    detail: str
    line: int = 0
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PthFileRecord:
    site_dir_label: str
    site_dir: str
    relpath: str
    full_path: str
    sha256: str
    size: int
    has_executable_import: bool
    executable_lines: list[dict[str, Any]] = field(default_factory=list)
    path_targets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StartupHookAuditResult:
    scanned_dirs: list[str]
    pth_files: list[PthFileRecord]
    customize_files: list[dict[str, Any]]
    editable_files: list[dict[str, Any]]
    findings: list[Finding]

    @property
    def ok(self) -> bool:
        return not any(f.severity in ("P0", "P1") for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "scanned_dirs": self.scanned_dirs,
            "pth_files": [p.to_dict() for p in self.pth_files],
            "customize_files": self.customize_files,
            "editable_files": self.editable_files,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class PackageRecord:
    name: str
    normalized_name: str
    version: str
    dist_info: str
    installer: str
    record_sha256: str
    verified_files: int
    total_record_entries: int
    has_direct_url: bool
    direct_url: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SiteDirAuditResult:
    label: str
    path: str
    exists: bool
    packages: list[PackageRecord]
    total_verified_files: int
    orphan_bin_scripts: list[str]
    findings: list[Finding]

    @property
    def ok(self) -> bool:
        return not any(f.severity in ("P0", "P1") for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "label": self.label,
            "path": self.path,
            "exists": self.exists,
            "package_count": len(self.packages),
            "total_verified_files": self.total_verified_files,
            "orphan_bin_scripts": self.orphan_bin_scripts,
            "packages": [p.to_dict() for p in self.packages],
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class VerificationReport:
    ok: bool
    fail_on: str
    site_audits: list[SiteDirAuditResult]
    startup_hooks: StartupHookAuditResult
    manifest_findings: list[Finding]
    hygiene_findings: list[Finding]
    shadowed_packages: dict[str, list[dict[str, str]]]

    def all_findings(self) -> list[Finding]:
        out: list[Finding] = []
        for s in self.site_audits:
            out.extend(s.findings)
        out.extend(self.startup_hooks.findings)
        out.extend(self.manifest_findings)
        out.extend(self.hygiene_findings)
        return out

    def to_dict(self) -> dict[str, Any]:
        all_f = self.all_findings()
        counts: dict[str, int] = {"P0": 0, "P1": 0, "P2": 0, "INFO": 0}
        for f in all_f:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return {
            "ok": self.ok,
            "fail_on": self.fail_on,
            "severity_counts": counts,
            "total_packages": sum(len(s.packages) for s in self.site_audits),
            "total_verified_files": sum(s.total_verified_files for s in self.site_audits),
            "shadowed_packages": self.shadowed_packages,
            "site_audits": [s.to_dict() for s in self.site_audits],
            "startup_hooks": self.startup_hooks.to_dict(),
            "manifest_findings": [f.to_dict() for f in self.manifest_findings],
            "hygiene_findings": [f.to_dict() for f in self.hygiene_findings],
        }


def normalize_pkg_name(name: str) -> str:
    return NORMALIZE_PKG_RE.sub("-", name).lower()


def sha256_hex_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_b64_urlsafe_file(path: Path) -> tuple[str, int]:
    """Compute PEP 376 RECORD sha256 (URL-safe base64 without '=') and byte length."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    digest = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode("ascii")
    return digest, size


def _is_code_file(name: str) -> bool:
    if name.endswith(CODE_EXTENSIONS):
        return True
    if ".so." in name:
        return True
    return False


def _is_executable_pth_line(raw_line: str) -> bool:
    """Detect Python site.py executable `.pth` lines and suspicious code-exec lines."""
    # Python site.addpackage checks `line.startswith(("import ", "import\t"))`
    if raw_line.startswith(("import ", "import\t")):
        return True
    stripped = raw_line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    # Catch whitespace-padded or obfuscated executable attempts
    if stripped.startswith(("import ", "import\t", "from ")):
        return True
    if any(tok in stripped for tok in ("__import__(", "exec(", "eval(", ";")):
        return True
    return False


def _parse_pth_file(site_dir: Path, pth_path: Path, site_dir_label: str = "") -> PthFileRecord:
    raw = pth_path.read_text(encoding="utf-8", errors="replace")
    exec_lines: list[dict[str, Any]] = []
    targets: list[str] = []
    for idx, line in enumerate(raw.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _is_executable_pth_line(line):
            exec_lines.append({"line": idx, "text": line[:200]})
        else:
            targets.append(stripped)
    return PthFileRecord(
        site_dir_label=site_dir_label or _site_label(site_dir),
        site_dir=str(site_dir),
        relpath=str(pth_path.relative_to(site_dir)),
        full_path=str(pth_path),
        sha256=sha256_hex_file(pth_path),
        size=pth_path.stat().st_size,
        has_executable_import=bool(exec_lines),
        executable_lines=exec_lines,
        path_targets=targets,
    )


def _site_label(site_dir: Path) -> str:
    s = str(site_dir)
    if s == "/dev/shm/gb300_pydeps":
        return "gb300_pydeps"
    if "/exp4k_stage/venv/" in s:
        return "exp4k_venv"
    if "/video_data/env/" in s:
        return "video_data_env"
    parts = [p for p in site_dir.parts if p not in ("/", "lib", "lib64", "site-packages") and not p.startswith("python3.")]
    return "_".join(parts[-2:]) if parts else site_dir.name


def discover_active_site_dirs(
    extra_site_dirs: Sequence[Path] | None = None,
    follow_pth_chains: bool = True,
) -> list[tuple[str, Path]]:
    """Discover active site-packages directories (plus `.pth`-chained package dirs)."""
    candidates: list[Path] = []
    if extra_site_dirs:
        for p in extra_site_dirs:
            if p.is_dir():
                candidates.append(p)
    for sp in site.getsitepackages():
        p = Path(sp)
        if p.is_dir():
            candidates.append(p)
    if site.ENABLE_USER_SITE:
        up = Path(site.getusersitepackages())
        if up.is_dir():
            candidates.append(up)

    seen: set[Path] = set()
    ordered: list[tuple[str, Path]] = []
    queue = list(candidates)

    while queue:
        cur = queue.pop(0)
        resolved = cur.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        ordered.append((_site_label(resolved), resolved))

        if follow_pth_chains:
            for pth in sorted(resolved.glob("*.pth")):
                if not pth.is_file():
                    continue
                rec = _parse_pth_file(resolved, pth)
                for tgt in rec.path_targets:
                    tp = Path(tgt)
                    if not tp.is_absolute():
                        tp = (resolved / tp).resolve()
                    else:
                        tp = tp.resolve()
                    # Follow chained directories that look like package/site-packages roots
                    if tp.is_dir() and tp not in seen and any(tp.glob("*.dist-info")):
                        queue.append(tp)

    return ordered


def _is_unsafe_world_writable_dir(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    mode = st.st_mode
    if not stat.S_ISDIR(mode):
        return False
    world_write = bool(mode & stat.S_IWOTH)
    sticky = bool(mode & stat.S_ISVTX)
    # World-writable without sticky bit is always unsafe; sticky dirs like /tmp are also unsafe targets for .pth
    if world_write and not sticky:
        return True
    if str(path.resolve()) in ("/tmp", "/var/tmp", "/dev/shm"):
        return True
    return False


def audit_startup_hooks(
    site_dirs: Sequence[tuple[str, Path]],
    pth_allowlist: Sequence[Mapping[str, Any]] | None = None,
    customize_allowlist: Sequence[Mapping[str, Any]] | None = None,
    check_stdlib_customize: bool = False,
) -> StartupHookAuditResult:
    """Audit `.pth`, `sitecustomize.py`, `usercustomize.py`, and editable hooks (fail-closed)."""
    scanned: list[str] = []
    pth_records: list[PthFileRecord] = []
    customize_files: list[dict[str, Any]] = []
    editable_files: list[dict[str, Any]] = []
    findings: list[Finding] = []

    allow_pth_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    allow_pth_by_full: dict[str, Mapping[str, Any]] = {}
    if pth_allowlist is not None:
        for entry in pth_allowlist:
            lbl = str(entry.get("site_dir_label", ""))
            rel = str(entry.get("relpath", ""))
            if lbl and rel:
                allow_pth_by_key[(lbl, rel)] = entry
            fp = str(entry.get("full_path", ""))
            if fp:
                allow_pth_by_full[fp] = entry

    allow_cust_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in (customize_allowlist or []):
        allow_cust_by_key[(str(entry.get("dir", "")), str(entry.get("filename", "")))] = entry

    dirs_to_scan: list[tuple[str, Path, bool]] = [(lbl, d, True) for lbl, d in site_dirs]
    if check_stdlib_customize:
        stdlib_dir = Path(os.__file__).resolve().parent
        dirs_to_scan.append(("stdlib", stdlib_dir, False))

    seen_dirs: set[Path] = set()
    for label, sdir, scan_pth in dirs_to_scan:
        if not sdir.is_dir():
            continue
        rdir = sdir.resolve()
        if rdir in seen_dirs:
            continue
        seen_dirs.add(rdir)
        scanned.append(str(rdir))

        for entry in sorted(rdir.iterdir()):
            name = entry.name

            # Catch both sitecustomize.py / usercustomize.py files AND package directories!
            if entry.is_dir() and name in ("sitecustomize", "usercustomize"):
                init_py = entry / "__init__.py"
                digest = sha256_hex_file(init_py) if init_py.is_file() else ""
                info = {
                    "site_dir_label": label,
                    "dir": str(rdir),
                    "filename": f"{name}/__init__.py" if init_py.is_file() else f"{name}/",
                    "full_path": str(entry),
                    "sha256": digest,
                    "size": init_py.stat().st_size if init_py.is_file() else 0,
                }
                customize_files.append(info)
                findings.append(
                    Finding(
                        severity="P0",
                        category="unexpected_customize_hook",
                        location=str(entry),
                        detail=f"Unexpected startup hook package directory {name}/ found in {rdir}",
                    )
                )
                continue

            if not entry.is_file():
                continue

            if name in CUSTOMIZE_FILENAMES:
                digest = sha256_hex_file(entry)
                info = {
                    "site_dir_label": label,
                    "dir": str(rdir),
                    "filename": name,
                    "full_path": str(entry),
                    "sha256": digest,
                    "size": entry.stat().st_size,
                }
                customize_files.append(info)
                allowed = allow_cust_by_key.get((str(rdir), name)) or allow_cust_by_key.get((label, name))
                if allowed is None:
                    findings.append(
                        Finding(
                            severity="P0",
                            category="unexpected_customize_hook",
                            location=str(entry),
                            detail=f"Unexpected startup hook {name} (sha256={digest[:16]}...) not in allowlist",
                        )
                    )
                elif allowed.get("sha256") != digest:
                    findings.append(
                        Finding(
                            severity="P0",
                            category="customize_hook_hash_mismatch",
                            location=str(entry),
                            detail=f"{name} SHA-256 mismatch: expected {allowed.get('sha256')}, got {digest}",
                        )
                    )

            elif scan_pth and name.endswith(".pth"):
                rec = _parse_pth_file(rdir, entry, site_dir_label=label)
                pth_records.append(rec)

                # Check path targets for world-writable directories
                for tgt in rec.path_targets:
                    tp = Path(tgt) if Path(tgt).is_absolute() else (rdir / tgt)
                    if tp.exists() and _is_unsafe_world_writable_dir(tp):
                        findings.append(
                            Finding(
                                severity="P0",
                                category="pth_world_writable_target",
                                location=str(entry),
                                detail=f".pth target directory is world-writable / unsafe: {tp}",
                            )
                        )

                if pth_allowlist is not None:
                    allowed = allow_pth_by_key.get((label, rec.relpath)) or allow_pth_by_full.get(rec.full_path)
                    if allowed is None:
                        sev_detail = (
                            "WITH EXECUTABLE IMPORT" if rec.has_executable_import else "path-only"
                        )
                        findings.append(
                            Finding(
                                severity="P0",
                                category="unexpected_pth_file",
                                location=str(entry),
                                detail=f"Unexpected .pth file ({sev_detail}, sha256={rec.sha256[:16]}...) not in allowlist",
                            )
                        )
                    else:
                        if allowed.get("sha256") != rec.sha256:
                            findings.append(
                                Finding(
                                    severity="P0",
                                    category="pth_hash_mismatch",
                                    location=str(entry),
                                    detail=f".pth SHA-256 tampered: expected {allowed.get('sha256')}, got {rec.sha256}",
                                )
                            )
                        if rec.has_executable_import and not bool(allowed.get("allow_executable_import", False)):
                            findings.append(
                                Finding(
                                    severity="P0",
                                    category="unexpected_executable_pth",
                                    location=str(entry),
                                    detail=f"Allowlisted .pth contains unauthorized executable line(s): {rec.executable_lines}",
                                )
                            )
                else:
                    # Without a manifest allowlist, fail closed on ANY executable .pth hook
                    if rec.has_executable_import:
                        findings.append(
                            Finding(
                                severity="P0",
                                category="executable_pth_import",
                                location=str(entry),
                                detail=f"Executable .pth startup hook detected without allowlist: {rec.executable_lines}",
                            )
                        )

            elif scan_pth and (name.startswith("__editable__") or name.startswith("_editable_impl")):
                digest = sha256_hex_file(entry)
                editable_files.append(
                    {
                        "site_dir_label": label,
                        "filename": name,
                        "full_path": str(entry),
                        "sha256": digest,
                    }
                )
                findings.append(
                    Finding(
                        severity="P2",
                        category="editable_finder_hook",
                        location=str(entry),
                        detail=f"Editable install finder hook present ({name}, sha256={digest[:16]}...)",
                    )
                )

    return StartupHookAuditResult(
        scanned_dirs=scanned,
        pth_files=pth_records,
        customize_files=customize_files,
        editable_files=editable_files,
        findings=findings,
    )


def _parse_dist_metadata(dist_info: Path) -> tuple[str, str]:
    meta = dist_info / "METADATA"
    name = dist_info.name.split("-", 1)[0]
    version = "unknown"
    if not meta.is_file():
        return name, version
    with meta.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "":
                break
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Version:"):
                version = line.split(":", 1)[1].strip()
    return name, version


def _is_permitted_record_target(site_dir: Path, resolved_target: Path) -> bool:
    """Validate RECORD paths stay inside site_dir or the owning venv's bin/share/include dirs."""
    site_resolved = site_dir.resolve()
    try:
        resolved_target.relative_to(site_resolved)
        return True
    except ValueError:
        pass
    # Standard venv layout: <venv>/lib/pythonX.Y/site-packages/../../../{bin,include,share,etc}/...
    if site_resolved.name == "site-packages" and len(site_resolved.parents) >= 3:
        venv_root = site_resolved.parents[2]
        for sub in ("bin", "Scripts", "include", "share", "etc"):
            allowed_root = (venv_root / sub).resolve()
            try:
                resolved_target.relative_to(allowed_root)
                return True
            except ValueError:
                continue
    return False


def verify_site_dir_records(
    label: str,
    site_dir: Path,
    *,
    max_workers: int = 16,
    allow_direct_urls: bool = False,
    allowed_unowned_pth: set[str] | None = None,
    allowed_orphan_bins: set[str] | None = None,
) -> SiteDirAuditResult:
    """Verify every dist-info/RECORD SHA-256 hash & detect tampered/missing/orphan files."""
    findings: list[Finding] = []
    packages: list[PackageRecord] = []
    orphan_bin_scripts: list[str] = []

    if not site_dir.is_dir():
        findings.append(
            Finding(
                severity="P1",
                category="site_dir_missing",
                location=str(site_dir),
                detail=f"Configured site-packages directory does not exist: {site_dir}",
            )
        )
        return SiteDirAuditResult(
            label=label,
            path=str(site_dir),
            exists=False,
            packages=[],
            total_verified_files=0,
            orphan_bin_scripts=[],
            findings=findings,
        )

    site_resolved = site_dir.resolve()
    owned_relpaths: set[str] = set()
    owned_resolved_paths: set[Path] = set()
    hash_jobs: list[tuple[str, str, Path, str, str]] = []
    pkg_verified_counts: dict[str, int] = {}

    for dist_info in sorted(site_resolved.glob("*.dist-info")):
        if not dist_info.is_dir():
            continue
        name, version = _parse_dist_metadata(dist_info)
        norm_name = normalize_pkg_name(name)
        installer_p = dist_info / "INSTALLER"
        installer = (
            installer_p.read_text(encoding="utf-8", errors="replace").strip()
            if installer_p.is_file()
            else "<missing>"
        )
        direct_url_p = dist_info / "direct_url.json"
        direct_url = None
        if direct_url_p.is_file():
            try:
                direct_url = json.loads(direct_url_p.read_text(encoding="utf-8"))
            except Exception as e:
                direct_url = {"parse_error": str(e)}
            if not allow_direct_urls:
                findings.append(
                    Finding(
                        severity="P1",
                        category="unexpected_direct_url",
                        location=str(direct_url_p),
                        detail=f"Package {name}=={version} installed via direct_url.json: {json.dumps(direct_url)[:200]}",
                    )
                )

        record_p = dist_info / "RECORD"
        if not record_p.is_file():
            findings.append(
                Finding(
                    severity="P0",
                    category="missing_record_file",
                    location=str(record_p),
                    detail=f"Distribution {dist_info.name} is missing PEP 376 RECORD file",
                )
            )
            packages.append(
                PackageRecord(
                    name=name,
                    normalized_name=norm_name,
                    version=version,
                    dist_info=dist_info.name,
                    installer=installer,
                    record_sha256="",
                    verified_files=0,
                    total_record_entries=0,
                    has_direct_url=direct_url is not None,
                    direct_url=direct_url,
                )
            )
            continue

        record_sha256 = sha256_hex_file(record_p)
        total_entries = 0
        pkg_verified_counts[dist_info.name] = 0

        with record_p.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                rel = row[0]
                hash_spec = row[1] if len(row) > 1 else ""
                size_str = row[2] if len(row) > 2 else ""
                total_entries += 1

                raw_target = site_resolved / rel
                resolved_target = raw_target.resolve()

                if not _is_permitted_record_target(site_resolved, resolved_target):
                    findings.append(
                        Finding(
                            severity="P0",
                            category="record_path_traversal",
                            location=f"{record_p}:{rel}",
                            detail=f"RECORD entry escapes site/venv boundary: {rel!r} -> {resolved_target}",
                        )
                    )
                    continue

                owned_resolved_paths.add(resolved_target)
                try:
                    in_site_rel = str(resolved_target.relative_to(site_resolved))
                    owned_relpaths.add(in_site_rel)
                except ValueError:
                    pass

                # Skip __pycache__/*.pyc and dist-info/RECORD itself (PEP 376)
                rel_parts = Path(rel).parts
                if "__pycache__" in rel_parts or rel.endswith(".pyc"):
                    continue
                if resolved_target == record_p.resolve():
                    continue

                if not resolved_target.exists():
                    findings.append(
                        Finding(
                            severity="P1",
                            category="missing_record_target",
                            location=f"{site_resolved}/{rel}",
                            detail=f"File listed in {dist_info.name}/RECORD is missing on disk: {rel}",
                        )
                    )
                    continue

                if not hash_spec:
                    if _is_code_file(resolved_target.name) or "bin" in rel_parts:
                        findings.append(
                            Finding(
                                severity="P1",
                                category="unhashed_record_entry",
                                location=f"{site_resolved}/{rel}",
                                detail=f"Code/executable entry in {dist_info.name}/RECORD has no SHA-256 digest: {rel}",
                            )
                        )
                    continue

                hash_jobs.append((dist_info.name, rel, resolved_target, hash_spec, size_str))
                pkg_verified_counts[dist_info.name] += 1

        packages.append(
            PackageRecord(
                name=name,
                normalized_name=norm_name,
                version=version,
                dist_info=dist_info.name,
                installer=installer,
                record_sha256=record_sha256,
                verified_files=pkg_verified_counts[dist_info.name],
                total_record_entries=total_entries,
                has_direct_url=direct_url is not None,
                direct_url=direct_url,
            )
        )

    def _verify_one(job: tuple[str, str, Path, str, str]) -> Finding | None:
        dist_name, rel, target, hash_spec, size_str = job
        if not hash_spec.startswith("sha256="):
            return Finding(
                severity="P1",
                category="non_sha256_record_hash",
                location=str(target),
                detail=f"{dist_name}/RECORD uses non-sha256 digest {hash_spec!r} for {rel}",
            )
        expected = hash_spec[len("sha256=") :]
        try:
            actual, actual_size = sha256_b64_urlsafe_file(target)
        except OSError as e:
            return Finding(
                severity="P0",
                category="record_read_error",
                location=str(target),
                detail=f"Cannot read {rel} listed in {dist_name}/RECORD: {e}",
            )
        if actual != expected:
            return Finding(
                severity="P0",
                category="hash_mismatch",
                location=str(target),
                detail=(
                    f"TAMPERED FILE in {dist_name}: {rel} sha256 mismatch "
                    f"(expected={expected}, actual={actual}, size={actual_size})"
                ),
            )
        if size_str and str(actual_size) != size_str:
            return Finding(
                severity="P1",
                category="size_mismatch",
                location=str(target),
                detail=f"Size mismatch in {dist_name}: {rel} expected={size_str}, actual={actual_size}",
            )
        return None

    workers = max(1, min(int(max_workers), 32))
    if workers == 1 or len(hash_jobs) < 16:
        for job in hash_jobs:
            f = _verify_one(job)
            if f is not None:
                findings.append(f)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for f in pool.map(_verify_one, hash_jobs):
                if f is not None:
                    findings.append(f)

    # Detect orphan .py / .so / .pth files not owned by any RECORD
    allowed_pth_set = allowed_unowned_pth or set()
    for root, dirs, files in os.walk(site_resolved):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_root = os.path.relpath(root, site_resolved)
        for fn in sorted(files):
            if not _is_code_file(fn):
                continue
            rel_p = fn if rel_root == "." else os.path.join(rel_root, fn)
            norm_rel = os.path.normpath(rel_p)
            if norm_rel in owned_relpaths:
                continue
            if fn.endswith(".pth") and norm_rel in allowed_pth_set:
                continue
            full_p = Path(root) / fn
            findings.append(
                Finding(
                    severity="P0",
                    category="orphan_code_file",
                    location=str(full_p),
                    detail=f"Unowned code file in {label} not tracked by any dist-info/RECORD: {norm_rel}",
                )
            )

    # Check target-dir bin/ or venv bin/ for unowned non-boilerplate scripts
    bin_dir = site_resolved / "bin"
    if not bin_dir.is_dir() and site_resolved.name == "site-packages" and len(site_resolved.parents) >= 3:
        cand_bin = site_resolved.parents[2] / "bin"
        if cand_bin.is_dir():
            bin_dir = cand_bin
    if bin_dir.is_dir():
        allow_bins = allowed_orphan_bins or set()
        for b in sorted(bin_dir.iterdir()):
            if b.name.startswith(("activate", "deactivate", "python", "pydoc")):
                continue
            if b.resolve() not in owned_resolved_paths:
                orphan_bin_scripts.append(b.name)
                if b.name not in allow_bins:
                    findings.append(
                        Finding(
                            severity="P2",
                            category="orphan_bin_script",
                            location=str(b),
                            detail=f"Executable script in {bin_dir} is not owned by any dist-info/RECORD: {b.name}",
                        )
                    )

    return SiteDirAuditResult(
        label=label,
        path=str(site_resolved),
        exists=True,
        packages=packages,
        total_verified_files=len(hash_jobs),
        orphan_bin_scripts=orphan_bin_scripts,
        findings=findings,
    )


def generate_env_manifest(
    site_dirs: Sequence[tuple[str, Path]],
    *,
    output_path: Path | None = None,
    max_workers: int = 16,
    force: bool = False,
) -> dict[str, Any]:
    """Generate a pinned `env_integrity_manifest.json` from verified live environments."""
    # First inspect startup hooks to collect current .pth files
    hook_res = audit_startup_hooks(site_dirs, pth_allowlist=None, customize_allowlist=None)
    if hook_res.customize_files and not force:
        raise RuntimeError(f"Refusing to snapshot environment containing customize hooks: {hook_res.customize_files}")

    pth_allowlist: list[dict[str, Any]] = []
    pth_by_label: dict[str, set[str]] = {}
    for pth in hook_res.pth_files:
        lbl = pth.site_dir_label
        pth_by_label.setdefault(lbl, set()).add(pth.relpath)
        allow_exec = False
        reason = "path-only venv chain"
        if pth.has_executable_import:
            # Only allow setuptools' standard distutils-precedence.pth automatically
            if pth.relpath == "distutils-precedence.pth" and "_distutils_hack" in json.dumps(pth.executable_lines):
                allow_exec = True
                reason = "setuptools standard distutils-precedence.pth (verified against setuptools RECORD)"
            elif not force:
                raise RuntimeError(
                    f"Refusing to auto-allowlist unexpected executable .pth hook: {pth.full_path} ({pth.executable_lines})"
                )
            else:
                allow_exec = True
                reason = "explicitly forced executable .pth"
        pth_allowlist.append(
            {
                "site_dir_label": lbl,
                "site_dir": pth.site_dir,
                "relpath": pth.relpath,
                "full_path": pth.full_path,
                "sha256": pth.sha256,
                "size": pth.size,
                "has_executable_import": pth.has_executable_import,
                "allow_executable_import": allow_exec,
                "reason": reason,
            }
        )

    site_entries: list[dict[str, Any]] = []
    for label, sdir in site_dirs:
        audit = verify_site_dir_records(
            label,
            sdir,
            max_workers=max_workers,
            allowed_unowned_pth=pth_by_label.get(label, set()),
        )
        hard_errors = [f for f in audit.findings if f.severity in ("P0", "P1")]
        if hard_errors and not force:
            raise RuntimeError(
                f"Refusing to generate manifest from unverified site dir {sdir}: "
                f"{[f.to_dict() for f in hard_errors[:5]]}"
            )
        pkgs_map = {
            p.normalized_name: {
                "name": p.name,
                "version": p.version,
                "dist_info": p.dist_info,
                "installer": p.installer,
                "record_sha256": p.record_sha256,
                "verified_files": p.verified_files,
                "has_direct_url": p.has_direct_url,
            }
            for p in sorted(audit.packages, key=lambda x: x.normalized_name)
        }
        site_entries.append(
            {
                "label": label,
                "path": str(sdir.resolve()),
                "package_count": len(pkgs_map),
                "total_verified_files": audit.total_verified_files,
                "allowed_orphan_bin_scripts": sorted(audit.orphan_bin_scripts),
                "packages": pkgs_map,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "sys_executable": sys.executable,
        "pth_allowlist": pth_allowlist,
        "customize_allowlist": [],
        "site_dirs": site_entries,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return manifest


def check_runtime_env_hygiene(
    environ: Mapping[str, str] | None = None,
    git_dir: Path | None = None,
) -> list[Finding]:
    """Check env vars & .git/hooks for dependency confusion / loader hijack (NEVER logs secrets)."""
    env = os.environ if environ is None else environ
    findings: list[Finding] = []

    # 1. Dependency-confusion index overrides
    for var in ("PIP_EXTRA_INDEX_URL", "UV_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST", "PIP_FIND_LINKS"):
        val = env.get(var, "").strip()
        if val:
            redacted = re.sub(r"(https?://)[^/@]+@", r"\1<REDACTED>@", val)
            findings.append(
                Finding(
                    severity="P1",
                    category="dependency_confusion_env",
                    location=f"env:{var}",
                    detail=f"{var} is set ({redacted}) — risk of dependency confusion against public PyPI",
                )
            )

    # 2. LD_PRELOAD hijack
    if env.get("LD_PRELOAD", "").strip():
        findings.append(
            Finding(
                severity="P0",
                category="ld_preload_set",
                location="env:LD_PRELOAD",
                detail="LD_PRELOAD is set in active environment",
            )
        )

    # 3. PYTHONPATH empty/CWD entry injection (e.g. trailing ':')
    pypath = env.get("PYTHONPATH")
    if pypath is not None and pypath != "":
        parts = pypath.split(os.pathsep)
        if "" in parts or "." in parts:
            findings.append(
                Finding(
                    severity="P2",
                    category="pythonpath_cwd_injection",
                    location="env:PYTHONPATH",
                    detail="PYTHONPATH contains empty or '.' segment (trailing/leading ':'), injecting CWD into sys.path",
                )
            )

    # 4. Offline HuggingFace guard recommendation
    hf_offline = env.get("HF_HUB_OFFLINE", "").strip().lower()
    if hf_offline not in ("1", "true", "yes"):
        findings.append(
            Finding(
                severity="P2",
                category="hf_hub_offline_unset",
                location="env:HF_HUB_OFFLINE",
                detail="HF_HUB_OFFLINE=1 is not set; set HF_HUB_OFFLINE=1 during training to block unpinned Hub fetches",
            )
        )

    # 5. Active .git/hooks check
    if git_dir is not None:
        hooks_dir = git_dir / "hooks"
        if hooks_dir.is_dir():
            for h in sorted(hooks_dir.iterdir()):
                if h.is_file() and not h.name.endswith(".sample") and os.access(h, os.X_OK):
                    findings.append(
                        Finding(
                            severity="P1",
                            category="active_git_hook",
                            location=str(h),
                            detail=f"Executable custom git hook found: {h.name}",
                        )
                    )

    return findings


def verify_against_manifest(
    manifest: Mapping[str, Any] | None,
    *,
    site_dirs_override: Sequence[tuple[str, Path]] | None = None,
    max_workers: int = 16,
    fail_on: str = "P1",
    check_hygiene: bool = True,
    git_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> VerificationReport:
    """Verify active Python environments against RECORD hashes, `.pth` allowlist, and manifest."""
    if site_dirs_override is not None:
        site_dirs = list(site_dirs_override)
    elif manifest is not None and manifest.get("site_dirs"):
        site_dirs = [(e["label"], Path(e["path"])) for e in manifest["site_dirs"]]
    else:
        site_dirs = discover_active_site_dirs(extra_site_dirs=DEFAULT_EXTRA_SITE_DIRS)

    pth_allowlist = manifest.get("pth_allowlist") if manifest is not None else None
    customize_allowlist = manifest.get("customize_allowlist") if manifest is not None else None

    hook_res = audit_startup_hooks(
        site_dirs,
        pth_allowlist=pth_allowlist,
        customize_allowlist=customize_allowlist,
        check_stdlib_customize=(site_dirs_override is None),
    )

    allow_pth_by_label: dict[str, set[str]] = {}
    if pth_allowlist is not None:
        for entry in pth_allowlist:
            allow_pth_by_label.setdefault(str(entry.get("site_dir_label", "")), set()).add(
                str(entry.get("relpath", ""))
            )

    manifest_sites_by_label: dict[str, Mapping[str, Any]] = {}
    if manifest is not None:
        for entry in manifest.get("site_dirs", []):
            manifest_sites_by_label[str(entry["label"])] = entry

    site_audits: list[SiteDirAuditResult] = []
    manifest_findings: list[Finding] = []
    pkg_locations: dict[str, list[dict[str, str]]] = {}

    for label, sdir in site_dirs:
        m_site = manifest_sites_by_label.get(label)
        allowed_bins = set(m_site.get("allowed_orphan_bin_scripts", [])) if m_site else set()
        audit = verify_site_dir_records(
            label,
            sdir,
            max_workers=max_workers,
            allowed_unowned_pth=allow_pth_by_label.get(label, set()),
            allowed_orphan_bins=allowed_bins,
        )
        site_audits.append(audit)

        for p in audit.packages:
            pkg_locations.setdefault(p.normalized_name, []).append(
                {"env": label, "name": p.name, "version": p.version, "installer": p.installer}
            )

        if m_site is not None and audit.exists:
            expected_pkgs: Mapping[str, Mapping[str, Any]] = m_site.get("packages", {})
            actual_pkgs = {p.normalized_name: p for p in audit.packages}

            for norm, exp in sorted(expected_pkgs.items()):
                if norm not in actual_pkgs:
                    manifest_findings.append(
                        Finding(
                            severity="P1",
                            category="manifest_missing_package",
                            location=f"{label}:{exp['name']}",
                            detail=f"Pinned package {exp['name']}=={exp['version']} missing from {sdir}",
                        )
                    )
                    continue
                act = actual_pkgs[norm]
                if act.version != exp["version"]:
                    manifest_findings.append(
                        Finding(
                            severity="P0",
                            category="manifest_version_mismatch",
                            location=f"{label}:{act.name}",
                            detail=f"Package version drifted: expected {exp['version']}, got {act.version}",
                        )
                    )
                if act.record_sha256 != exp["record_sha256"]:
                    manifest_findings.append(
                        Finding(
                            severity="P0",
                            category="manifest_record_sha256_mismatch",
                            location=f"{sdir}/{act.dist_info}/RECORD",
                            detail=(
                                f"RECORD file SHA-256 changed for {act.name}=={act.version} "
                                f"(expected={exp['record_sha256'][:16]}..., actual={act.record_sha256[:16]}...) "
                                "— indicates package or RECORD tampering"
                            ),
                        )
                    )

            for norm, act in sorted(actual_pkgs.items()):
                if norm not in expected_pkgs:
                    manifest_findings.append(
                        Finding(
                            severity="P0",
                            category="manifest_unexpected_package",
                            location=f"{label}:{act.name}=={act.version}",
                            detail=f"Unpinned package {act.name}=={act.version} found in {sdir} (not in manifest)",
                        )
                    )

    shadowed = {k: v for k, v in sorted(pkg_locations.items()) if len(v) > 1}
    hygiene_findings = (
        check_runtime_env_hygiene(environ=environ, git_dir=git_dir) if check_hygiene else []
    )

    fail_rank = SEVERITY_ORDER.get(fail_on, 1)
    all_f = [f for s in site_audits for f in s.findings] + hook_res.findings + manifest_findings + hygiene_findings
    ok = not any(SEVERITY_ORDER.get(f.severity, 3) <= fail_rank for f in all_f)

    return VerificationReport(
        ok=ok,
        fail_on=fail_on,
        site_audits=site_audits,
        startup_hooks=hook_res,
        manifest_findings=manifest_findings,
        hygiene_findings=hygiene_findings,
        shadowed_packages=shadowed,
    )


# ---------------------------------------------------------------------------
# Static AST & Shell Supply-Chain Scanner
# ---------------------------------------------------------------------------


def _dotted_name(node: ast.AST) -> str:
    """Return dotted attribute name; never collapse `<expr>.attr` into bare `attr`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}"
    return "<expr>"


def _kw_map(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def _is_const_bool(node: ast.AST | None, expected: bool) -> bool:
    return isinstance(node, ast.Constant) and node.value is expected


def _line_has_allow(lines: list[str], lineno: int, category: str) -> bool:
    if 1 <= lineno <= len(lines):
        m = ALLOW_COMMENT_RE.search(lines[lineno - 1])
        if m:
            allowed = {tok.strip() for tok in m.group(1).split(",")}
            return category in allowed or "*" in allowed
    return False


def _dict_literal_has_true_key(node: ast.AST, key_name: str) -> bool:
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == key_name and _is_const_bool(v, True):
                return True
    return False


def _extract_cmd_string(node: ast.AST) -> str:
    """Extract constant string or list-of-strings command text from AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        parts: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                parts.append(elt.value)
            else:
                parts.append("<arg>")
        return " ".join(parts)
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def scan_python_source(src: str, relpath: str) -> list[Finding]:
    """Static AST supply-chain scan of a single Python source string."""
    findings: list[Finding] = []
    try:
        tree = ast.parse(src, filename=relpath)
    except SyntaxError as e:
        findings.append(
            Finding(
                severity="INFO",
                category="syntax_error",
                location=relpath,
                line=e.lineno or 0,
                detail=f"SyntaxError while parsing {relpath}: {e}",
            )
        )
        return findings

    lines = src.splitlines()
    import_aliases: dict[str, str] = {}
    imported_roots: set[str] = set()
    # Track simple dict assignments containing trust_remote_code=True (e.g., kwargs = {"trust_remote_code": True})
    trc_dict_vars: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                import_aliases[alias.asname or alias.name] = alias.name
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_roots.add(mod.split(".")[0])
            for alias in node.names:
                local = alias.asname or alias.name
                import_aliases[local] = f"{mod}.{alias.name}" if mod else alias.name
        elif isinstance(node, ast.Assign):
            if _dict_literal_has_true_key(node.value, "trust_remote_code"):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        trc_dict_vars.add(t.id)

    def resolve_name(dotted: str) -> str:
        if not dotted or dotted.startswith("<expr>"):
            return dotted
        parts = dotted.split(".")
        head = parts[0]
        if head in import_aliases:
            parts[0] = import_aliases[head]
        return ".".join(parts)

    def add_finding(sev: str, cat: str, lineno: int, detail: str) -> None:
        if _line_has_allow(lines, lineno, cat):
            return
        snip = lines[lineno - 1].strip()[:180] if 1 <= lineno <= len(lines) else ""
        findings.append(
            Finding(
                severity=sev,
                category=cat,
                location=relpath,
                line=lineno,
                detail=detail,
                snippet=snip,
            )
        )

    for node in ast.walk(tree):
        # Catch subclassing pickle.Unpickler / _pickle.Unpickler / dill.Unpickler
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                b_res = resolve_name(_dotted_name(base))
                if b_res in ("pickle.Unpickler", "_pickle.Unpickler", "cPickle.Unpickler", "dill.Unpickler"):
                    add_finding(
                        "P1",
                        "unsafe_deserialization",
                        getattr(node, "lineno", 0),
                        f"Class {node.name} subclasses unsafe deserializer {b_res}",
                    )
            continue

        if not isinstance(node, ast.Call):
            continue

        raw_name = _dotted_name(node.func)
        res_name = resolve_name(raw_name)
        kws = _kw_map(node)
        lineno = getattr(node, "lineno", 0)

        # Handle getattr(torch, "load")(...) evasion pattern
        if raw_name == "getattr" and len(node.args) >= 2:
            if (
                resolve_name(_dotted_name(node.args[0])) == "torch"
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "load"
            ):
                add_finding(
                    "P1",
                    "torch_load_dynamic_getattr",
                    lineno,
                    "Dynamic getattr(torch, 'load') bypasses static weights_only=True enforcement",
                )
                continue

        # 1. torch.load / torch.serialization.load without explicit weights_only=True
        if res_name in ("torch.load", "torch.serialization.load") or raw_name in (
            "torch.load",
            "torch.serialization.load",
        ):
            wo = kws.get("weights_only")
            if wo is None:
                add_finding(
                    "P1",
                    "torch_load_missing_weights_only",
                    lineno,
                    "torch.load() missing explicit weights_only=True",
                )
            elif _is_const_bool(wo, False):
                add_finding(
                    "P1",
                    "torch_load_weights_only_false",
                    lineno,
                    "torch.load(..., weights_only=False) enables arbitrary pickle code execution",
                )
            elif not _is_const_bool(wo, True):
                add_finding(
                    "P1",
                    "torch_load_non_literal_weights_only",
                    lineno,
                    f"torch.load() has non-literal weights_only={ast.unparse(wo)}; require literal weights_only=True",
                )

        # 2. pickle / dill / cloudpickle / shelve / marshal / joblib / torch.package
        for mod, fn in UNSAFE_DESER_CALLS:
            target = f"{mod}.{fn}"
            if res_name == target or raw_name == target:
                add_finding(
                    "P1",
                    "unsafe_deserialization",
                    lineno,
                    f"Unsafe deserializer call {res_name}() allows arbitrary code execution",
                )
                break

        # 3. numpy.load(..., allow_pickle=True)
        if res_name in ("numpy.load", "np.load") and _is_const_bool(kws.get("allow_pickle"), True):
            add_finding(
                "P1",
                "numpy_load_allow_pickle",
                lineno,
                "numpy.load(..., allow_pickle=True) enables arbitrary pickle execution",
            )

        # 4. yaml.load without SafeLoader / yaml.unsafe_load / yaml.full_load
        if res_name in ("yaml.unsafe_load", "yaml.full_load"):
            add_finding(
                "P1",
                "yaml_unsafe_load",
                lineno,
                f"{res_name}() enables arbitrary object deserialization; use yaml.safe_load()",
            )
        elif res_name == "yaml.load":
            loader = kws.get("Loader")
            if loader is None and len(node.args) >= 2:
                loader = node.args[1]
            loader_tail = _dotted_name(loader).split(".")[-1] if loader is not None else ""
            if loader_tail not in SAFE_YAML_LOADERS:
                add_finding(
                    "P1",
                    "yaml_load_no_safeloader",
                    lineno,
                    f"yaml.load() without SafeLoader (Loader={loader_tail or 'None'}); use yaml.safe_load()",
                )

        # 5. trust_remote_code=True (direct kwarg or **kwargs dict)
        trc_flagged = False
        if "trust_remote_code" in kws and _is_const_bool(kws["trust_remote_code"], True):
            trc_flagged = True
        else:
            for kw in node.keywords:
                if kw.arg is None:
                    if _dict_literal_has_true_key(kw.value, "trust_remote_code"):
                        trc_flagged = True
                    elif isinstance(kw.value, ast.Name) and kw.value.id in trc_dict_vars:
                        trc_flagged = True
        if trc_flagged:
            add_finding(
                "P0",
                "trust_remote_code_true",
                lineno,
                f"{raw_name}(..., trust_remote_code=True) executes arbitrary remote Hub Python code",
            )

        # 6. HuggingFace downloads without pinned 40-char commit SHA revision= or local_files_only=True
        tail_method = raw_name.split(".")[-1] if raw_name else ""
        res_tail = res_name.split(".")[-1] if res_name else ""
        if tail_method in HF_DOWNLOAD_METHODS or res_tail in HF_DOWNLOAD_METHODS:
            rev = kws.get("revision")
            local_only = kws.get("local_files_only")
            rev_pinned = (
                isinstance(rev, ast.Constant)
                and isinstance(rev.value, str)
                and bool(HEX40_RE.match(rev.value))
            )
            if not rev_pinned and not _is_const_bool(local_only, True):
                add_finding(
                    "P1",
                    "hf_unpinned_download",
                    lineno,
                    f"{raw_name}() missing pinned 40-char commit SHA revision= or local_files_only=True",
                )

        # 7. Unhashed remote code/weight fetches (torch.hub, urllib.request.urlretrieve)
        for mod, fn in REMOTE_CODE_FETCH_CALLS:
            target = f"{mod}.{fn}"
            if res_name == target or raw_name == target:
                add_finding(
                    "P1",
                    "unhashed_remote_fetch",
                    lineno,
                    f"Remote unhashed fetch {res_name}() introduces supply-chain code/weight tampering risk",
                )
                break

        # 8. subprocess(..., shell=True) / os.system / os.popen + runtime pip/uv install
        if res_name.startswith("subprocess."):
            if _is_const_bool(kws.get("shell"), True):
                add_finding(
                    "P1",
                    "subprocess_shell_true",
                    lineno,
                    f"{res_name}(..., shell=True) exposes shell injection surface",
                )
            if node.args:
                cmd_text = _extract_cmd_string(node.args[0])
                if PIP_INSTALL_CMD_RE.search(cmd_text) and not SAFE_INSTALL_FLAGS_RE.search(cmd_text):
                    add_finding(
                        "P1",
                        "runtime_pip_install",
                        lineno,
                        f"Runtime unpinned package install via {res_name}: {cmd_text[:120]}",
                    )
        elif res_name in ("os.system", "os.popen"):
            add_finding(
                "P1",
                "os_system_popen",
                lineno,
                f"{res_name}() invokes shell execution; use subprocess.run([...], shell=False)",
            )
        elif res_name in ("pip.main", "pip._internal.cli.main.main"):
            add_finding(
                "P1",
                "runtime_pip_install",
                lineno,
                f"Runtime pip invocation via {res_name}()",
            )

        # 9. Bare or aliased eval() / exec() (NOT model.eval() or <expr>.eval()!)
        if res_name in ("eval", "exec", "builtins.eval", "builtins.exec"):
            add_finding(
                "P1",
                "dynamic_eval_exec",
                lineno,
                f"Dynamic {res_name}() executes arbitrary Python code",
            )

        # 10. tarfile.extractall() without filter=
        if "tarfile" in imported_roots and tail_method == "extractall" and "filter" not in kws:
            add_finding(
                "P1",
                "tarfile_unsafe_extractall",
                lineno,
                "tarfile.extractall() without filter='data' is vulnerable to path traversal (CVE-2007-4559)",
            )

    return findings


def scan_shell_source(src: str, relpath: str) -> list[Finding]:
    """Static supply-chain scan of a shell script (.sh)."""
    findings: list[Finding] = []
    lines = src.splitlines()
    for idx, raw_line in enumerate(lines, 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if SHELL_LD_PRELOAD_RE.search(stripped) and not _line_has_allow(lines, idx, "shell_ld_preload"):
            findings.append(
                Finding(
                    severity="P0",
                    category="shell_ld_preload",
                    location=relpath,
                    line=idx,
                    detail="LD_PRELOAD injection surface in shell script",
                    snippet=stripped[:180],
                )
            )
        if SHELL_CURL_PIPE_RE.search(stripped) and not _line_has_allow(lines, idx, "shell_curl_pipe_sh"):
            findings.append(
                Finding(
                    severity="P0",
                    category="shell_curl_pipe_sh",
                    location=relpath,
                    line=idx,
                    detail="Unverified remote script piped directly to shell (curl/wget | sh)",
                    snippet=stripped[:180],
                )
            )
        if (
            PIP_INSTALL_CMD_RE.search(stripped)
            and not SAFE_INSTALL_FLAGS_RE.search(stripped)
            and not _line_has_allow(lines, idx, "shell_unpinned_pkg_install")
        ):
            findings.append(
                Finding(
                    severity="P1",
                    category="shell_unpinned_pkg_install",
                    location=relpath,
                    line=idx,
                    detail="Unpinned pip/uv install without --require-hashes / --offline / --locked",
                    snippet=stripped[:180],
                )
            )
        if SHELL_PYTHONPATH_TRAILING_RE.search(stripped) and not _line_has_allow(
            lines, idx, "shell_pythonpath_trailing_colon"
        ):
            findings.append(
                Finding(
                    severity="P2",
                    category="shell_pythonpath_trailing_colon",
                    location=relpath,
                    line=idx,
                    detail="Trailing ':' in PYTHONPATH=${...}:${PYTHONPATH:-} injects CWD ('') into sys.path when unset; use ${PYTHONPATH:+:${PYTHONPATH}}",
                    snippet=stripped[:180],
                )
            )
        if SHELL_TMP_LOCK_RE.search(stripped) and not _line_has_allow(lines, idx, "shell_world_writable_tmp_lock"):
            findings.append(
                Finding(
                    severity="P2",
                    category="shell_world_writable_tmp_lock",
                    location=relpath,
                    line=idx,
                    detail="Lock file placed in world-writable /tmp; prefer user-owned dir (e.g., /dev/shm/gb300_cache or XDG_RUNTIME_DIR)",
                    snippet=stripped[:180],
                )
            )
    return findings


def scan_paths(
    paths: Sequence[Path],
    *,
    repo_root: Path | None = None,
    fail_on: str = "P1",
) -> dict[str, Any]:
    """Scan Python and shell files across one or more files/directories."""
    findings: list[Finding] = []
    scanned_py = 0
    scanned_sh = 0
    base = repo_root.resolve() if repo_root else None

    def _rel(fp: Path) -> str:
        if base is not None:
            try:
                return str(fp.resolve().relative_to(base))
            except ValueError:
                pass
        return str(fp)

    files_to_scan: list[Path] = []
    for target in paths:
        if target.is_file():
            files_to_scan.append(target)
        elif target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for fn in sorted(files):
                    if fn.endswith((".py", ".sh")):
                        files_to_scan.append(Path(root) / fn)

    for fp in files_to_scan:
        rel = _rel(fp)
        src = fp.read_text(encoding="utf-8", errors="replace")
        if fp.suffix == ".py":
            scanned_py += 1
            findings.extend(scan_python_source(src, rel))
        elif fp.suffix == ".sh":
            scanned_sh += 1
            findings.extend(scan_shell_source(src, rel))

    fail_rank = SEVERITY_ORDER.get(fail_on, 1)
    counts: dict[str, int] = {"P0": 0, "P1": 0, "P2": 0, "INFO": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    ok = not any(SEVERITY_ORDER.get(f.severity, 3) <= fail_rank for f in findings)

    return {
        "ok": ok,
        "fail_on": fail_on,
        "scanned_py_files": scanned_py,
        "scanned_sh_files": scanned_sh,
        "severity_counts": counts,
        "findings": [f.to_dict() for f in findings],
    }


# ---------------------------------------------------------------------------
# Hash-Pinned Wheel-Only Lockfile Generator (stdlib tomllib over uv.lock)
# ---------------------------------------------------------------------------


def _is_linux_applicable_wheel(url: str) -> bool:
    fn = url.rsplit("/", 1)[-1]
    if not fn.endswith(".whl"):
        return False
    # Universal pure-Python wheels
    if "-none-any.whl" in fn:
        return True
    # Linux wheels (manylinux / musllinux / linux_aarch64 / linux_x86_64)
    if "linux" in fn:
        return True
    return False


def generate_locked_requirements(
    uv_lock_path: Path = DEFAULT_UV_LOCK_PATH,
    *,
    output_path: Path | None = None,
    linux_only: bool = True,
) -> str:
    """Generate hash-pinned, wheel-only requirements-gb300-locked.txt from uv.lock."""
    lock_data = tomllib.loads(uv_lock_path.read_text(encoding="utf-8"))
    packages = lock_data.get("package", [])

    # Identify packages strictly scoped to non-Linux platforms (e.g., colorama on win32, httpx2-jsfetch on emscripten)
    non_linux_only = {"colorama", "httpx2-jsfetch"}

    lines: list[str] = [
        "# =============================================================================",
        "# GB300 / B300 Supply-Chain Hardened Lockfile (requirements-gb300-locked.txt)",
        "# =============================================================================",
        f"# Source lockfile : {uv_lock_path.name} (sha256:{sha256_hex_file(uv_lock_path)})",
        "# Registry        : https://pypi.org/simple (ONLY — no extra-index-url!)",
        "# Policy          : Wheel-only SHA-256 hashes (zero sdist setup.py execution!)",
        "#",
        "# Hardened installation (pip):",
        "#   HF_HUB_OFFLINE=1 pip install --require-hashes --only-binary=:all: \\",
        "#       --no-deps -r gb300_speedup_lab/security/requirements-gb300-locked.txt",
        "#",
        "# Hardened installation (uv, recommended on gemini1/gemini2/walnut):",
        "#   HF_HUB_OFFLINE=1 uv sync --project b300_400m_scratch --locked --extra dev",
        "#   # Or offline from pre-populated wheel cache:",
        "#   HF_HUB_OFFLINE=1 uv sync --project b300_400m_scratch --frozen --offline --extra dev",
        "#",
        "# Post-install integrity gate:",
        "#   CUDA_VISIBLE_DEVICES='' python gb300_speedup_lab/security/verify_deps_integrity.py --all",
        "# =============================================================================",
        "",
    ]

    emitted = 0
    for pkg in sorted(packages, key=lambda p: str(p.get("name", "")).lower()):
        src = pkg.get("source", {})
        if not isinstance(src, dict) or src.get("registry") != "https://pypi.org/simple":
            continue
        name = str(pkg["name"])
        version = str(pkg["version"])
        if linux_only and normalize_pkg_name(name) in non_linux_only:
            continue

        wheels = pkg.get("wheels", [])
        hashes: list[str] = []
        for w in wheels:
            h = str(w.get("hash", ""))
            url = str(w.get("url", ""))
            if not h.startswith("sha256:"):
                continue
            if linux_only and not _is_linux_applicable_wheel(url):
                continue
            hashes.append(h)

        # Fallback: if a registry package has wheels but none matched linux filter, skip on linux_only
        if not hashes:
            continue

        hashes = sorted(set(hashes))
        lines.append(f"{name}=={version} \\")
        for i, h in enumerate(hashes):
            suffix = " \\" if i < len(hashes) - 1 else ""
            lines.append(f"    --hash={h}{suffix}")
        emitted += 1

    lines.append("")
    lines.append(f"# Total hash-pinned Linux/universal wheel packages: {emitted}")
    content = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    return content


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GB300/B300 Python & ML Supply-Chain Integrity Verifier and AST Scanner"
    )
    p.add_argument("--all", action="store_true", help="Run --verify-env + --scan-repo together")
    p.add_argument("--verify-env", action="store_true", help="Verify RECORD SHA-256s, .pth allowlist, and manifest")
    p.add_argument("--generate-manifest", type=Path, default=None, help="Generate env_integrity_manifest.json to path")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Pinned manifest JSON path")
    p.add_argument("--no-manifest", action="store_true", help="Verify live RECORDs & .pth without comparing to manifest")
    p.add_argument("--site-dir", action="append", type=Path, default=None, help="Explicit site-packages dir(s) to verify")
    p.add_argument(
        "--extra-site-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional overlay site dir(s) (defaults to /dev/shm/gb300_pydeps if present)",
    )
    p.add_argument("--scan-repo", action="store_true", help="Run AST + shell supply-chain scanner")
    p.add_argument("--scan-path", action="append", type=Path, default=None, help="Path(s) to scan with --scan-repo")
    p.add_argument(
        "--include-upstream-readonly",
        action="store_true",
        help="Also scan b300_400m_scratch and hyena_attn_128m (read-only)",
    )
    p.add_argument("--generate-lockfile", action="store_true", help="Generate hash-pinned requirements-gb300-locked.txt")
    p.add_argument("--uv-lock", type=Path, default=DEFAULT_UV_LOCK_PATH, help="Input uv.lock path")
    p.add_argument("--lockfile-out", type=Path, default=DEFAULT_LOCKFILE_PATH, help="Output locked requirements path")
    p.add_argument("--fail-on", choices=("P0", "P1", "P2"), default="P1", help="Fail closed at or above this severity")
    p.add_argument("--workers", type=int, default=16, help="Parallel hashing threads (default: 16)")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--force", action="store_true", help="Allow --generate-manifest even with warnings")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not any((args.all, args.verify_env, args.generate_manifest, args.scan_repo, args.generate_lockfile)):
        args.all = True

    output_bundle: dict[str, Any] = {}
    overall_ok = True

    extra_dirs = args.extra_site_dir if args.extra_site_dir is not None else DEFAULT_EXTRA_SITE_DIRS

    if args.generate_manifest is not None:
        if args.site_dir:
            sdirs = [(_site_label(p.resolve()), p.resolve()) for p in args.site_dir]
        else:
            sdirs = discover_active_site_dirs(extra_site_dirs=extra_dirs, follow_pth_chains=True)
        manifest = generate_env_manifest(
            sdirs,
            output_path=args.generate_manifest,
            max_workers=args.workers,
            force=args.force,
        )
        output_bundle["generated_manifest"] = {
            "path": str(args.generate_manifest),
            "site_dir_count": len(manifest["site_dirs"]),
            "total_packages": sum(s["package_count"] for s in manifest["site_dirs"]),
            "total_verified_files": sum(s["total_verified_files"] for s in manifest["site_dirs"]),
            "pth_allowlist_count": len(manifest["pth_allowlist"]),
        }

    if args.generate_lockfile:
        text = generate_locked_requirements(args.uv_lock, output_path=args.lockfile_out, linux_only=True)
        pkg_lines = sum(1 for ln in text.splitlines() if "==" in ln and not ln.startswith("#"))
        hash_lines = sum(1 for ln in text.splitlines() if "--hash=sha256:" in ln)
        output_bundle["generated_lockfile"] = {
            "path": str(args.lockfile_out),
            "packages": pkg_lines,
            "wheel_hashes": hash_lines,
        }

    if args.all or args.verify_env:
        manifest_obj = None
        if not args.no_manifest and args.manifest.is_file():
            manifest_obj = json.loads(args.manifest.read_text(encoding="utf-8"))
        elif not args.no_manifest:
            overall_ok = False
            output_bundle["verify_env"] = {
                "ok": False,
                "error": f"Manifest not found at {args.manifest}; pass --no-manifest or generate first",
            }
        if args.no_manifest or manifest_obj is not None:
            sdirs_override = (
                [(_site_label(p.resolve()), p.resolve()) for p in args.site_dir] if args.site_dir else None
            )
            git_dir = REPO_ROOT / ".git" if (REPO_ROOT / ".git").is_dir() else None
            rep = verify_against_manifest(
                manifest_obj,
                site_dirs_override=sdirs_override,
                max_workers=args.workers,
                fail_on=args.fail_on,
                check_hygiene=True,
                git_dir=git_dir,
            )
            output_bundle["verify_env"] = rep.to_dict()
            overall_ok = overall_ok and rep.ok

    if args.all or args.scan_repo:
        scan_targets = list(args.scan_path) if args.scan_path else list(DEFAULT_SCAN_DIRS)
        if args.include_upstream_readonly:
            for up in ("b300_400m_scratch", "hyena_attn_128m"):
                p = REPO_ROOT / up
                if p.is_dir() and p not in scan_targets:
                    scan_targets.append(p)
        scan_res = scan_paths(scan_targets, repo_root=REPO_ROOT, fail_on=args.fail_on)
        output_bundle["scan_repo"] = scan_res
        overall_ok = overall_ok and bool(scan_res["ok"])

    output_bundle["overall_ok"] = overall_ok

    if args.json:
        print(json.dumps(output_bundle, indent=2))
    else:
        if "generated_manifest" in output_bundle:
            gm = output_bundle["generated_manifest"]
            print(
                f"[MANIFEST] Wrote {gm['path']} ({gm['total_packages']} pkgs, "
                f"{gm['total_verified_files']} verified files, {gm['pth_allowlist_count']} allowlisted .pth)"
            )
        if "generated_lockfile" in output_bundle:
            gl = output_bundle["generated_lockfile"]
            print(
                f"[LOCKFILE] Wrote {gl['path']} ({gl['packages']} Linux/universal pkgs, "
                f"{gl['wheel_hashes']} wheel SHA-256 hashes)"
            )
        if "verify_env" in output_bundle:
            ve = output_bundle["verify_env"]
            if "error" in ve:
                print(f"[ENV-VERIFY] FAIL: {ve['error']}")
            else:
                status = "PASS" if ve["ok"] else "FAIL"
                print(
                    f"[ENV-VERIFY] {status} | pkgs={ve['total_packages']} "
                    f"verified_files={ve['total_verified_files']} "
                    f"counts={ve['severity_counts']}"
                )
                for s in ve["site_audits"]:
                    for f in s["findings"]:
                        print(f"  [{f['severity']}] ({f['category']}) {f['location']}: {f['detail']}")
                for f in ve["startup_hooks"]["findings"]:
                    print(f"  [{f['severity']}] ({f['category']}) {f['location']}: {f['detail']}")
                for f in ve["manifest_findings"]:
                    print(f"  [{f['severity']}] ({f['category']}) {f['location']}: {f['detail']}")
                for f in ve["hygiene_findings"]:
                    print(f"  [{f['severity']}] ({f['category']}) {f['location']}: {f['detail']}")
        if "scan_repo" in output_bundle:
            sr = output_bundle["scan_repo"]
            status = "PASS" if sr["ok"] else "FAIL"
            print(
                f"[REPO-SCAN] {status} | py={sr['scanned_py_files']} sh={sr['scanned_sh_files']} "
                f"counts={sr['severity_counts']}"
            )
            for f in sr["findings"]:
                loc = f"{f['location']}:{f['line']}" if f["line"] else f["location"]
                print(f"  [{f['severity']}] ({f['category']}) {loc}: {f['detail']}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
