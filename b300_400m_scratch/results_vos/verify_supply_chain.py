#!/usr/bin/env python3
"""Offline supply-chain & package integrity verifier for `second-opt` (CPU-only, stdlib-only).

Verifies:
  1. uv_lock          - 100% SHA256 hash coverage, allowlisted PyPI registry, requirements-lock.txt parity.
  2. startup_hooks    - Strict *.pth allowlist (zero unexpected `import` hooks), zero sitecustomize/usercustomize,
                        zero untracked files or orphan .pyc files in site-packages, zero rogue .venv/bin entries.
  3. record_integrity - Full SHA256 verification of every hashed file in every *.dist-info/RECORD across .venv.
  4. git_hooks        - Audits .git/hooks across root, external/, data/, and .cache/ (allows only exact git-lfs stubs).
  5. venv_drift       - Diffs every installed .venv distribution against uv.lock, flags direct_url/VCS/drift/typosquats.
  6. pyproject        - Checks pinned direct dependencies, [tool.uv] exclude-newer cooldown, index-strategy, require-hashes.
  7. code_static      - AST + regex scan across src/, scripts/, tests/, results_vos/*.py for unsafe deserialization
                        (torch.load weights_only=False, pickle, np.load allow_pickle, yaml.load, eval/exec,
                        trust_remote_code, torch.hub, unpinned hf_hub_download, shell=True, runtime pip/curl installs).
  8. env_hygiene      - Flags empty/relative LD_LIBRARY_PATH segments (e.g. trailing `:`) that enable CWD dlopen hijack.

Usage (CPU-only, offline, strictly read-only):
  # Full strict audit (exits 2 on critical integrity tampering, 1 on hardening/policy violations, 0 on clean):
  CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python results_vos/verify_supply_chain.py

  # Pre-flight integrity gate (verifies RECORD hashes, .pth hooks, untracked files, git hooks, uv.lock hashes):
  CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python results_vos/verify_supply_chain.py --integrity-only
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import re
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Standard allowlisted registries
ALLOWED_REGISTRIES = frozenset({"https://pypi.org/simple"})

# Exact known-safe upstream setuptools distutils-precedence.pth payload
EXPECTED_DISTUTILS_PTH = (
    "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
    "enabled = os.environ.get(var, 'local') == 'local'; "
    "enabled and __import__('_distutils_hack').add_shim();"
)

# Standard uv venv boilerplate files in .venv/bin
ALLOWED_VENV_BIN_BOILERPLATE = frozenset({
    "activate",
    "activate.bat",
    "activate.csh",
    "activate.fish",
    "activate.nu",
    "activate.ps1",
    "activate.xsh",
    "activate_this.py",
    "deactivate.bat",
    "pydoc.bat",
    "python",
    "python3",
    "python3.12",
    "python3.13",
    "python3.14",
})

# High-value ML/Python packages to check Levenshtein distance against for un-locked drift packages
POPULAR_ML_PACKAGES = (
    "torch", "torchvision", "torchaudio", "triton", "numpy", "scipy", "pillow",
    "matplotlib", "huggingface-hub", "transformers", "tokenizers", "datasets",
    "accelerate", "safetensors", "pyarrow", "pandas", "einops", "opencv-python",
    "opencv-python-headless", "pycocotools", "av", "pytest", "setuptools", "wheel",
    "pip", "requests", "urllib3", "httpx", "httpcore", "anyio", "click", "pyyaml",
    "tqdm", "filelock", "fsspec", "jinja2", "networkx", "sympy", "packaging",
    "litellm", "openai", "anthropic", "boto3", "cryptography", "certifi", "idna",
)

# Standard Git LFS hook template pattern (verified line-by-line)
GIT_LFS_HOOK_NAMES = frozenset({"post-checkout", "post-commit", "post-merge", "pre-push"})
GIT_LFS_HOOK_RE = re.compile(
    r"^#!/bin/sh\n"
    r"command -v git-lfs >/dev/null 2>&1 \|\| \{ printf >&2 \"\\n%s\\n\\n\" "
    r"\"This repository is configured for Git LFS but 'git-lfs' was not found on your path\. "
    r"If you no longer wish to use Git LFS, remove this hook by deleting the '(post-checkout|post-commit|post-merge|pre-push)' "
    r"file in the hooks directory \(set by 'core\.hookspath'; usually '\.git/hooks'\)\.\"; exit 2; \}\n"
    r"git lfs \1 \"\$@\"\n?$"
)

HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
RUNTIME_INSTALL_RE = re.compile(
    r"""(?:\bpip3?\s+install\b|\buv\s+pip\s+install\b|\bcurl\s+-[a-zA-Z]*[sSfLoO]|\bwget\s+http)"""
)


@dataclass
class Finding:
    check: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    code: str
    message: str
    location: str = ""


def norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def find_site_packages(venv_dir: Path) -> Path:
    candidates = sorted(venv_dir.glob("lib/python*/site-packages"))
    if not candidates:
        raise FileNotFoundError(f"Could not find site-packages under {venv_dir}")
    return candidates[0]


def find_base_python_lib(venv_dir: Path) -> Path | None:
    cfg = venv_dir / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    home_bin: Path | None = None
    ver_info = ""
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        k, v = [x.strip() for x in line.split("=", 1)]
        if k == "home":
            home_bin = Path(v)
        elif k == "version_info":
            ver_info = v
    if home_bin is None:
        return None
    prefix = home_bin.parent
    mm = ".".join(ver_info.split(".")[:2]) if ver_info else ""
    if mm:
        cand = prefix / "lib" / f"python{mm}"
        if cand.is_dir():
            return cand
    cands = sorted((prefix / "lib").glob("python3.*")) if (prefix / "lib").is_dir() else []
    return cands[0] if cands else None


# ---------------------------------------------------------------------------
# Check 1: uv.lock hash coverage, allowlisted registries, requirements-lock.txt
# ---------------------------------------------------------------------------
def check_uv_lock(repo_root: Path) -> tuple[list[Finding], dict[str, dict[str, Any]], dict[str, Any]]:
    findings: list[Finding] = []
    lock_path = repo_root / "uv.lock"
    stats: dict[str, Any] = {"locked_packages": 0, "artifact_hashes": 0, "req_lock_checked": False}
    lock_map: dict[str, dict[str, Any]] = {}

    if not lock_path.is_file():
        findings.append(Finding("uv_lock", "CRITICAL", "MISSING_LOCK", "uv.lock not found", str(lock_path)))
        return findings, lock_map, stats

    try:
        with lock_path.open("rb") as f:
            lock = tomllib.load(f)
    except Exception as exc:
        findings.append(Finding("uv_lock", "CRITICAL", "CORRUPT_LOCK", f"Failed to parse uv.lock: {exc}", str(lock_path)))
        return findings, lock_map, stats

    pkgs = lock.get("package", [])
    stats["locked_packages"] = len(pkgs)

    for p in pkgs:
        name = str(p.get("name", ""))
        ver = str(p.get("version", ""))
        k = norm_pkg(name)
        src = p.get("source", {})
        lock_map[k] = p

        if "editable" in src or "virtual" in src:
            ed = src.get("editable") or src.get("virtual")
            if ed != ".":
                findings.append(
                    Finding("uv_lock", "HIGH", "UNEXPECTED_LOCAL_PKG", f"{name}=={ver} has unexpected local source {src}", "uv.lock")
                )
            continue

        reg = src.get("registry")
        if reg not in ALLOWED_REGISTRIES:
            findings.append(
                Finding("uv_lock", "CRITICAL", "UNAPPROVED_SOURCE", f"{name}=={ver} uses unapproved source {src}", "uv.lock")
            )

        sdist = p.get("sdist")
        wheels = p.get("wheels", [])
        if not sdist and not wheels:
            findings.append(
                Finding("uv_lock", "CRITICAL", "NO_ARTIFACTS", f"{name}=={ver} has zero wheels/sdists in uv.lock", "uv.lock")
            )
            continue

        if sdist:
            h = str(sdist.get("hash", ""))
            if not SHA256_RE.match(h):
                findings.append(Finding("uv_lock", "CRITICAL", "MISSING_SDIST_HASH", f"{name}=={ver} sdist missing valid sha256", "uv.lock"))
            else:
                stats["artifact_hashes"] += 1

        for w in wheels:
            h = str(w.get("hash", ""))
            if not SHA256_RE.match(h):
                findings.append(
                    Finding("uv_lock", "CRITICAL", "MISSING_WHEEL_HASH", f"{name}=={ver} wheel {w.get('url')} missing valid sha256", "uv.lock")
                )
            else:
                stats["artifact_hashes"] += 1

    # Verify requirements-lock.txt parity if present
    req_lock = repo_root / "requirements-lock.txt"
    if req_lock.is_file():
        stats["req_lock_checked"] = True
        parsed_reqs: dict[str, tuple[str, set[str]]] = {}
        raw_lines = req_lock.read_text(encoding="utf-8", errors="replace").splitlines()
        logical_lines: list[tuple[int, str]] = []
        buf = ""
        start_ln = 1
        for idx, ln in enumerate(raw_lines, 1):
            stripped = ln.strip()
            if not stripped or stripped.startswith("#"):
                if buf:
                    logical_lines.append((start_ln, buf))
                    buf = ""
                continue
            if not buf:
                start_ln = idx
            if stripped.endswith("\\"):
                buf += " " + stripped[:-1].strip()
            else:
                buf += " " + stripped
                logical_lines.append((start_ln, buf.strip()))
                buf = ""
        if buf:
            logical_lines.append((start_ln, buf.strip()))

        for ln_no, entry in logical_lines:
            if entry.startswith("--index-url "):
                idx_url = entry.split(None, 1)[1].strip()
                if idx_url not in ALLOWED_REGISTRIES:
                    findings.append(
                        Finding("uv_lock", "CRITICAL", "UNAPPROVED_REQ_INDEX", f"Unapproved --index-url {idx_url}", f"requirements-lock.txt:{ln_no}")
                    )
                continue
            if entry.startswith("-"):
                findings.append(
                    Finding("uv_lock", "HIGH", "UNEXPECTED_REQ_OPT", f"Unexpected pip option: {entry[:80]}", f"requirements-lock.txt:{ln_no}")
                )
                continue

            hashes = set(re.findall(r"--hash=(sha256:[0-9a-f]{64})", entry))
            spec_part = re.sub(r"--hash=\S+", "", entry).strip()
            spec_main = spec_part.split(";", 1)[0].strip()
            if "==" not in spec_main:
                findings.append(
                    Finding("uv_lock", "HIGH", "UNPINNED_REQ_LOCK", f"Non-exact pin in requirements-lock.txt: {spec_main}", f"requirements-lock.txt:{ln_no}")
                )
                continue
            if not hashes:
                findings.append(
                    Finding("uv_lock", "CRITICAL", "UNHASHED_REQ_LOCK", f"Entry missing --hash=sha256: {spec_main}", f"requirements-lock.txt:{ln_no}")
                )
                continue
            pname, pver = [x.strip() for x in spec_main.split("==", 1)]
            parsed_reqs[norm_pkg(pname)] = (pver, hashes)

        # Compare parsed_reqs vs uv.lock registry packages
        for k, p in lock_map.items():
            src = p.get("source", {})
            if "editable" in src or "virtual" in src:
                continue
            ver = str(p["version"])
            exp_hashes: set[str] = set()
            if p.get("sdist") and p["sdist"].get("hash"):
                exp_hashes.add(str(p["sdist"]["hash"]))
            for w in p.get("wheels", []):
                if w.get("hash"):
                    exp_hashes.add(str(w["hash"]))
            if k not in parsed_reqs:
                findings.append(
                    Finding("uv_lock", "HIGH", "REQ_LOCK_MISSING_PKG", f"{p['name']}=={ver} in uv.lock is missing from requirements-lock.txt", "requirements-lock.txt")
                )
                continue
            rver, rhashes = parsed_reqs[k]
            if rver != ver:
                findings.append(
                    Finding("uv_lock", "CRITICAL", "REQ_LOCK_VER_MISMATCH", f"{p['name']}: requirements-lock.txt={rver} vs uv.lock={ver}", "requirements-lock.txt")
                )
            if rhashes != exp_hashes:
                findings.append(
                    Finding("uv_lock", "CRITICAL", "REQ_LOCK_HASH_MISMATCH", f"{p['name']}=={ver}: hash set in requirements-lock.txt differs from uv.lock", "requirements-lock.txt")
                )

        for k in sorted(set(parsed_reqs) - set(lock_map)):
            findings.append(
                Finding("uv_lock", "CRITICAL", "REQ_LOCK_EXTRA_PKG", f"{k}=={parsed_reqs[k][0]} in requirements-lock.txt is not in uv.lock", "requirements-lock.txt")
            )

    return findings, lock_map, stats


# ---------------------------------------------------------------------------
# Check 2: Startup hooks (.pth, sitecustomize, usercustomize, untracked files)
# ---------------------------------------------------------------------------
def check_startup_hooks(repo_root: Path, venv_dir: Path, sp: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    stats: dict[str, Any] = {
        "pth_files": 0,
        "untracked_site_files": 0,
        "orphan_pyc_files": 0,
        "untracked_bin_files": 0,
    }

    # Build tracked set from RECORD files first
    tracked: set[Path] = set()
    setuptools_tracked_pth: set[Path] = set()
    for di in sorted(sp.glob("*.dist-info")):
        rec = di / "RECORD"
        if not rec.is_file():
            continue
        is_setuptools = di.name.lower().startswith("setuptools-")
        with rec.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                p = (sp / row[0]).resolve()
                tracked.add(p)
                if is_setuptools and row[0].endswith(".pth"):
                    setuptools_tracked_pth.add(p)

    # 2a. Inspect ALL .pth files in .venv site-packages
    expected_editable_src = str((repo_root / "src").resolve())
    for pth in sorted(sp.rglob("*.pth")):
        stats["pth_files"] += 1
        rel = str(pth.relative_to(sp))
        content = pth.read_text(encoding="utf-8", errors="replace")
        non_empty = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")]

        if rel == "__editable__.second_opt-0.1.0.pth":
            if len(non_empty) != 1 or Path(non_empty[0]).resolve() != Path(expected_editable_src):
                findings.append(
                    Finding("startup_hooks", "CRITICAL", "TAMPERED_EDITABLE_PTH", f"Unexpected content in {rel}: {non_empty!r}", str(pth))
                )
            for ln in non_empty:
                if ln.startswith(("import ", "import\t")):
                    findings.append(
                        Finding("startup_hooks", "CRITICAL", "EXEC_IN_EDITABLE_PTH", f"Executable import line in {rel}: {ln!r}", str(pth))
                    )
        elif rel == "distutils-precedence.pth":
            if pth.resolve() not in setuptools_tracked_pth:
                findings.append(
                    Finding("startup_hooks", "CRITICAL", "UNTRACKED_DISTUTILS_PTH", "distutils-precedence.pth is not tracked by setuptools RECORD", str(pth))
                )
            if len(non_empty) != 1 or non_empty[0] != EXPECTED_DISTUTILS_PTH:
                findings.append(
                    Finding("startup_hooks", "CRITICAL", "TAMPERED_DISTUTILS_PTH", f"distutils-precedence.pth modified: {non_empty!r}", str(pth))
                )
        else:
            has_import = any(ln.startswith(("import ", "import\t")) for ln in non_empty)
            code = "ROGUE_EXEC_PTH" if has_import else "UNEXPECTED_PTH"
            findings.append(
                Finding("startup_hooks", "CRITICAL", code, f"Unexpected .pth file ({'EXECUTABLE IMPORT HOOK!' if has_import else 'non-allowlisted'}): {non_empty[:3]!r}", str(pth))
            )

    # 2b. Check sitecustomize.py / usercustomize.py in site-packages and base Python lib
    search_roots = [sp]
    base_lib = find_base_python_lib(venv_dir)
    if base_lib is not None and base_lib.is_dir():
        search_roots.append(base_lib)
        # Also check base Python's site-packages or lib for .pth files
        for pth in sorted(base_lib.glob("*.pth")) + sorted((base_lib / "site-packages").glob("*.pth") if (base_lib / "site-packages").is_dir() else []):
            findings.append(Finding("startup_hooks", "CRITICAL", "BASE_PYTHON_PTH", f"Unexpected .pth in base Python: {pth}", str(pth)))

    for sroot in search_roots:
        for bad_name in ("sitecustomize.py", "usercustomize.py"):
            cand = sroot / bad_name
            if cand.exists():
                findings.append(Finding("startup_hooks", "CRITICAL", "CUSTOMIZE_HOOK", f"Startup hook {bad_name} present", str(cand)))

    # 2c. Check untracked non-.pyc files and orphan .pyc files in site-packages
    for root, _dirs, files in os.walk(sp):
        rpath = Path(root)
        for fn in files:
            fp = (rpath / fn).resolve()
            if fp not in tracked:
                if fn.endswith(".pyc"):
                    stem = fn.split(".")[0]
                    if not (rpath.parent / f"{stem}.py").exists():
                        stats["orphan_pyc_files"] += 1
                        findings.append(
                            Finding("startup_hooks", "CRITICAL", "ORPHAN_PYC", f"Orphan .pyc without matching .py: {fp.relative_to(sp)}", str(fp))
                        )
                else:
                    stats["untracked_site_files"] += 1
                    findings.append(
                        Finding("startup_hooks", "CRITICAL", "UNTRACKED_SITE_FILE", f"Untracked file in site-packages (not in any RECORD): {fp.relative_to(sp)}", str(fp))
                    )

    # 2d. Check untracked entries in .venv/bin
    bin_dir = venv_dir / "bin"
    if bin_dir.is_dir():
        py_resolved = (bin_dir / "python").resolve() if (bin_dir / "python").exists() else None
        for entry in sorted(bin_dir.iterdir()):
            if entry.name in ALLOWED_VENV_BIN_BOILERPLATE:
                continue
            r = entry.resolve()
            if r not in tracked and (py_resolved is None or r != py_resolved):
                stats["untracked_bin_files"] += 1
                findings.append(
                    Finding("startup_hooks", "CRITICAL", "UNTRACKED_VENV_BIN", f"Untracked executable in .venv/bin: {entry.name}", str(entry))
                )

    return findings, stats


# ---------------------------------------------------------------------------
# Check 3: .dist-info/RECORD full SHA256 verification
# ---------------------------------------------------------------------------
def check_record_integrity(sp: Path, skip_hash: bool = False) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    stats = {"dists_checked": 0, "record_rows": 0, "files_hashed": 0, "mismatches": 0, "missing": 0}

    for di in sorted(sp.glob("*.dist-info")):
        stats["dists_checked"] += 1
        rec = di / "RECORD"
        if not rec.is_file():
            findings.append(Finding("record_integrity", "CRITICAL", "MISSING_RECORD", f"{di.name} has no RECORD file", str(di)))
            continue
        with rec.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                stats["record_rows"] += 1
                rel_path = row[0]
                hash_spec = row[1] if len(row) > 1 else ""
                target = (sp / rel_path).resolve()

                if not hash_spec:
                    allowed_unhashed = (
                        rel_path.endswith(".pyc")
                        or rel_path.endswith("/RECORD")
                        or rel_path.endswith("/INSTALLER")
                        or rel_path.endswith("/REQUESTED")
                        or rel_path.endswith("/direct_url.json")
                    )
                    if not allowed_unhashed:
                        findings.append(
                            Finding("record_integrity", "CRITICAL", "UNHASHED_RECORD_ENTRY", f"Unhashed file in {di.name}/RECORD: {rel_path}", str(target))
                        )
                    continue

                if not target.is_file():
                    stats["missing"] += 1
                    findings.append(
                        Finding("record_integrity", "CRITICAL", "MISSING_RECORD_FILE", f"File listed in {di.name}/RECORD is missing: {rel_path}", str(target))
                    )
                    continue

                if skip_hash:
                    continue

                if "=" not in hash_spec:
                    findings.append(
                        Finding("record_integrity", "CRITICAL", "BAD_HASH_SPEC", f"Malformed hash spec {hash_spec!r} for {rel_path}", str(rec))
                    )
                    continue

                algo, expected_b64 = hash_spec.split("=", 1)
                if algo.lower() not in {"sha256", "sha384", "sha512"}:
                    findings.append(
                        Finding("record_integrity", "HIGH", "WEAK_RECORD_ALGO", f"Weak hash algo {algo} for {rel_path}", str(rec))
                    )
                h = hashlib.new(algo)
                with target.open("rb") as tf:
                    while chunk := tf.read(1024 * 1024):
                        h.update(chunk)
                actual_b64 = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode("ascii")
                stats["files_hashed"] += 1
                if actual_b64 != expected_b64:
                    stats["mismatches"] += 1
                    findings.append(
                        Finding(
                            "record_integrity",
                            "CRITICAL",
                            "RECORD_SHA256_MISMATCH",
                            f"TAMPERING DETECTED in {di.name}: {rel_path} (expected {expected_b64[:16]}..., got {actual_b64[:16]}...)",
                            str(target),
                        )
                    )

    return findings, stats


# ---------------------------------------------------------------------------
# Check 4: Git hooks across root, external/, data/, .cache/
# ---------------------------------------------------------------------------
def check_git_hooks(repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    stats = {"git_dirs_scanned": 0, "active_hooks": 0, "lfs_hooks_ok": 0}

    git_dirs: list[Path] = []
    if (repo_root / ".git").is_dir():
        git_dirs.append(repo_root / ".git")
    for sub in ("external", "data", ".cache"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        # Bounded walk depth <= 3 to avoid traversing massive cache trees (triton_r*, inductor_r*)
        for p1 in sorted(base.iterdir()):
            if not p1.is_dir():
                continue
            if (p1 / ".git").is_dir():
                git_dirs.append(p1 / ".git")
            elif p1.name not in {"inductor", "triton_r0", "triton_r1", "triton_r2", "triton_r3", "triton_r4", "triton_r5", "triton_r6", "triton_r7", "vos_cache", "finewebedu10B"} and not p1.name.startswith(("inductor_r", "triton_r")):
                for p2 in sorted(p1.iterdir()):
                    if p2.is_dir() and (p2 / ".git").is_dir():
                        git_dirs.append(p2 / ".git")

    for gd in sorted(set(git_dirs)):
        stats["git_dirs_scanned"] += 1
        hdir = gd / "hooks"
        if not hdir.is_dir():
            continue
        for hk in sorted(hdir.iterdir()):
            if not hk.is_file() or hk.name.endswith(".sample"):
                continue
            stats["active_hooks"] += 1
            txt = hk.read_text(encoding="utf-8", errors="replace")
            if hk.name in GIT_LFS_HOOK_NAMES and GIT_LFS_HOOK_RE.match(txt):
                stats["lfs_hooks_ok"] += 1
            else:
                findings.append(
                    Finding("git_hooks", "CRITICAL", "ROGUE_GIT_HOOK", f"Non-standard active git hook {hk.name}", str(hk.relative_to(repo_root)))
                )

    return findings, stats


# ---------------------------------------------------------------------------
# Check 5: .venv vs uv.lock allowlist, direct_url, installer, typosquat check
# ---------------------------------------------------------------------------
def check_venv_drift(
    repo_root: Path,
    sp: Path,
    lock_map: dict[str, dict[str, Any]],
) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    stats = {"installed_dists": 0, "drift_pkgs": 0, "version_mismatches": 0}

    # Flag legacy .egg-info / .egg-link
    for egg in sorted(sp.glob("*.egg*")):
        findings.append(Finding("venv_drift", "HIGH", "LEGACY_EGG", f"Legacy egg artifact in site-packages: {egg.name}", str(egg)))

    expected_editable_url = f"file://{repo_root.resolve()}"
    for di in sorted(sp.glob("*.dist-info")):
        stats["installed_dists"] += 1
        dist = importlib_metadata.PathDistribution(di)
        name = str(dist.metadata["Name"])
        ver = str(dist.version)
        k = norm_pkg(name)

        installer = (di / "INSTALLER").read_text(encoding="utf-8").strip() if (di / "INSTALLER").is_file() else ""
        if installer != "uv":
            findings.append(
                Finding("venv_drift", "MEDIUM", "NON_UV_INSTALLER", f"{name}=={ver} has INSTALLER={installer!r} (expected 'uv')", str(di))
            )

        du_path = di / "direct_url.json"
        if du_path.is_file():
            try:
                du = json.loads(du_path.read_text(encoding="utf-8"))
            except Exception:
                du = {}
            is_expected_editable = (
                k == "second-opt"
                and du.get("url") == expected_editable_url
                and isinstance(du.get("dir_info"), dict)
                and du["dir_info"].get("editable") is True
            )
            if not is_expected_editable:
                findings.append(
                    Finding("venv_drift", "CRITICAL", "UNAPPROVED_DIRECT_URL", f"{name}=={ver} installed from direct_url: {du}", str(du_path))
                )

        if k not in lock_map:
            stats["drift_pkgs"] += 1
            findings.append(
                Finding("venv_drift", "HIGH", "DRIFT_PACKAGE", f"{name}=={ver} is installed in .venv but absent from uv.lock (no lock hash!)", str(di.name))
            )
            # Typosquatting check on unlocked packages
            for pop in POPULAR_ML_PACKAGES:
                if k == pop:
                    continue
                d_lev = levenshtein(k, pop)
                if 0 < d_lev <= 2 and min(len(k), len(pop)) >= 4:
                    findings.append(
                        Finding("venv_drift", "CRITICAL", "POTENTIAL_TYPOSQUAT", f"Unlocked package {name!r} is edit-distance {d_lev} from popular package {pop!r}", str(di.name))
                    )
        else:
            lock_ver = str(lock_map[k].get("version", ""))
            if lock_ver and ver != lock_ver:
                stats["version_mismatches"] += 1
                findings.append(
                    Finding("venv_drift", "HIGH", "VERSION_MISMATCH", f"{name}: .venv={ver} vs uv.lock={lock_ver}", str(di.name))
                )

    return findings, stats


# ---------------------------------------------------------------------------
# Check 6: pyproject.toml dependency pinning & [tool.uv] hardening policy
# ---------------------------------------------------------------------------
def check_pyproject(repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    pp_path = repo_root / "pyproject.toml"
    stats = {"unpinned_deps": 0, "has_exclude_newer": False, "has_explicit_index": False}

    if not pp_path.is_file():
        findings.append(Finding("pyproject", "HIGH", "MISSING_PYPROJECT", "pyproject.toml not found", str(pp_path)))
        return findings, stats

    with pp_path.open("rb") as f:
        pp = tomllib.load(f)

    def _is_pinned(spec: str) -> bool:
        s = spec.split(";", 1)[0].strip()
        # Accept exact == or upper-bounded (>=x,<y or ~=x.y)
        return ("==" in s) or ("<" in s) or ("~=" in s)

    # Check build-system.requires
    for req in pp.get("build-system", {}).get("requires", []):
        if not _is_pinned(str(req)):
            stats["unpinned_deps"] += 1
            findings.append(Finding("pyproject", "MEDIUM", "UNPINNED_BUILD_DEP", f"Unpinned build-system.requires: {req!r}", "pyproject.toml"))

    # Check project.dependencies & optional-dependencies
    proj = pp.get("project", {})
    for req in proj.get("dependencies", []):
        if not _is_pinned(str(req)):
            stats["unpinned_deps"] += 1
            findings.append(Finding("pyproject", "HIGH", "UNPINNED_DEP", f"Unpinned project dependency: {req!r}", "pyproject.toml"))
    for grp, reqs in proj.get("optional-dependencies", {}).items():
        for req in reqs:
            if not _is_pinned(str(req)):
                stats["unpinned_deps"] += 1
                findings.append(Finding("pyproject", "HIGH", "UNPINNED_OPT_DEP", f"Unpinned optional-dependencies[{grp}]: {req!r}", "pyproject.toml"))

    # Check [tool.uv] hardening controls
    uv_cfg = pp.get("tool", {}).get("uv", {})
    if not uv_cfg.get("exclude-newer"):
        findings.append(Finding("pyproject", "HIGH", "MISSING_COOLDOWN", "[tool.uv].exclude-newer release cooldown is not configured", "pyproject.toml"))
    else:
        stats["has_exclude_newer"] = True

    if uv_cfg.get("index-strategy") != "first-index":
        findings.append(Finding("pyproject", "MEDIUM", "MISSING_INDEX_STRATEGY", "[tool.uv].index-strategy = 'first-index' not explicitly set", "pyproject.toml"))

    indexes = uv_cfg.get("index", [])
    if not indexes:
        findings.append(Finding("pyproject", "MEDIUM", "MISSING_EXPLICIT_INDEX", "No explicit [[tool.uv.index]] configured (e.g. https://pypi.org/simple)", "pyproject.toml"))
    else:
        stats["has_explicit_index"] = True
        for ix in indexes:
            url = str(ix.get("url", ""))
            if url not in ALLOWED_REGISTRIES:
                findings.append(Finding("pyproject", "CRITICAL", "UNAPPROVED_PYPROJECT_INDEX", f"Unapproved [[tool.uv.index]] url={url!r}", "pyproject.toml"))

    uv_pip = uv_cfg.get("pip", {})
    if not uv_pip.get("require-hashes"):
        findings.append(Finding("pyproject", "MEDIUM", "MISSING_PIP_REQUIRE_HASHES", "[tool.uv.pip].require-hashes = true is not configured", "pyproject.toml"))

    return findings, stats


# ---------------------------------------------------------------------------
# Check 7: Static AST + regex codebase supply-chain & deserialization scan
# ---------------------------------------------------------------------------
def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _kw_map(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def check_code_static(repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    stats = {"py_files_scanned": 0}
    self_path = Path(__file__).resolve()

    py_files: list[Path] = []
    for area in ("src", "scripts", "tests"):
        base = repo_root / area
        if base.is_dir():
            py_files.extend(sorted(base.rglob("*.py")))
    # Also scan top-level scripts in results_vos/ (excluding this verifier itself)
    rv = repo_root / "results_vos"
    if rv.is_dir():
        for p in sorted(rv.glob("*.py")):
            if p.resolve() != self_path:
                py_files.append(p)

    for p in py_files:
        stats["py_files_scanned"] += 1
        rel = str(p.relative_to(repo_root))
        src = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            findings.append(Finding("code_static", "MEDIUM", "SYNTAX_ERROR", f"Could not parse Python file: {exc}", rel))
            continue

        # Track string constants assigned at module top-level (for checking revision=PINNED_REV)
        str_consts: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        str_consts[tgt.id] = node.value.value

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = _dotted_name(node.func)
            kws = _kw_map(node)
            loc = f"{rel}:{node.lineno}"

            # 1. torch.load without weights_only=True
            if fn == "torch.load":
                wo = kws.get("weights_only")
                is_safe = isinstance(wo, ast.Constant) and wo.value is True
                if not is_safe:
                    findings.append(
                        Finding("code_static", "HIGH", "UNSAFE_TORCH_LOAD", "torch.load() without explicit weights_only=True (pickle RCE risk)", loc)
                    )

            # 2. Raw pickle / dill / cloudpickle / joblib / marshal / shelve
            elif fn in {
                "pickle.load", "pickle.loads", "cPickle.load", "cPickle.loads",
                "_pickle.load", "_pickle.loads", "dill.load", "dill.loads",
                "cloudpickle.load", "cloudpickle.loads", "joblib.load",
                "marshal.load", "marshal.loads", "shelve.open",
            }:
                findings.append(Finding("code_static", "HIGH", "UNSAFE_PICKLE", f"Unsafe deserialization call {fn}()", loc))

            # 3. np.load allow_pickle=True or omitted
            elif fn in {"np.load", "numpy.load"}:
                ap = kws.get("allow_pickle")
                if isinstance(ap, ast.Constant) and ap.value is True:
                    findings.append(Finding("code_static", "HIGH", "UNSAFE_NP_LOAD", "np.load(..., allow_pickle=True) enables pickle RCE", loc))
                elif not (isinstance(ap, ast.Constant) and ap.value is False):
                    findings.append(Finding("code_static", "LOW", "IMPLICIT_NP_LOAD", "np.load() omits explicit allow_pickle=False", loc))

            # 4. yaml.load / unsafe_load
            elif fn in {"yaml.load", "yaml.load_all", "yaml.unsafe_load"}:
                ldr = kws.get("Loader")
                ldr_name = _dotted_name(ldr) if ldr is not None else ""
                if fn == "yaml.unsafe_load" or ldr_name not in {"yaml.SafeLoader", "yaml.CSafeLoader", "SafeLoader", "CSafeLoader"}:
                    findings.append(Finding("code_static", "HIGH", "UNSAFE_YAML_LOAD", f"{fn}() without SafeLoader", loc))

            # 5. Builtin eval() / exec() (NOT obj.eval()!)
            elif isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                findings.append(Finding("code_static", "HIGH", "DYNAMIC_EVAL_EXEC", f"Builtin {node.func.id}() call", loc))

            # 6. trust_remote_code=True anywhere
            trc = kws.get("trust_remote_code")
            if isinstance(trc, ast.Constant) and trc.value is True:
                findings.append(Finding("code_static", "CRITICAL", "TRUST_REMOTE_CODE", f"{fn}(..., trust_remote_code=True) executes arbitrary remote code", loc))

            # 7. torch.hub
            if fn.startswith("torch.hub.") or fn.endswith(".load_state_dict_from_url"):
                findings.append(Finding("code_static", "HIGH", "TORCH_HUB_DOWNLOAD", f"Unverified remote code/weight loader {fn}()", loc))

            # 8. hf_hub_download / snapshot_download / from_pretrained without pinned 40-char revision
            if fn in {"hf_hub_download", "huggingface_hub.hf_hub_download", "snapshot_download", "huggingface_hub.snapshot_download"} or fn.endswith(".from_pretrained"):
                rev_node = kws.get("revision")
                pinned = False
                if isinstance(rev_node, ast.Constant) and isinstance(rev_node.value, str) and HEX40_RE.match(rev_node.value):
                    pinned = True
                elif isinstance(rev_node, ast.Name) and rev_node.id in str_consts and HEX40_RE.match(str_consts[rev_node.id]):
                    pinned = True
                if not pinned:
                    findings.append(
                        Finding("code_static", "HIGH", "UNPINNED_HF_DOWNLOAD", f"{fn}() missing pinned 40-char commit SHA revision=", loc)
                    )

            # 9. subprocess shell=True / os.system / os.popen
            if fn in {"os.system", "os.popen"}:
                findings.append(Finding("code_static", "HIGH", "OS_SHELL_EXEC", f"Shell execution via {fn}()", loc))
            elif fn.startswith("subprocess."):
                sh = kws.get("shell")
                if isinstance(sh, ast.Constant) and sh.value is True:
                    findings.append(Finding("code_static", "HIGH", "SUBPROCESS_SHELL_TRUE", f"{fn}(..., shell=True)", loc))

            # 10. tarfile/zipfile extractall/extract
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"extractall", "extract"}:
                flt = kws.get("filter")
                if not (isinstance(flt, ast.Constant) and flt.value == "data"):
                    findings.append(Finding("code_static", "HIGH", "UNSAFE_ARCHIVE_EXTRACT", f".{node.func.attr}() without filter='data' (path traversal risk)", loc))

            # 11. Runtime install / curl / wget inside string arguments of subprocess calls
            if fn.startswith("subprocess.") or fn in {"os.system", "os.popen"}:
                for arg in list(node.args) + list(kws.values()):
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and RUNTIME_INSTALL_RE.search(sub.value):
                            findings.append(
                                Finding("code_static", "CRITICAL", "RUNTIME_NET_INSTALL", f"Runtime package/network install in {fn}(): {sub.value[:80]!r}", loc)
                            )

    return findings, stats


# ---------------------------------------------------------------------------
# Check 8: Runtime environment hygiene (LD_LIBRARY_PATH trailing colon, etc.)
# ---------------------------------------------------------------------------
def check_env_hygiene() -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    pyp = os.environ.get("PYTHONPATH", "")
    stats = {"ld_library_path_set": bool(ld), "pythonpath_set": bool(pyp)}
    if ld:
        parts = ld.split(":")
        if any(p == "" or p == "." or not p.startswith("/") for p in parts):
            findings.append(
                Finding(
                    "env_hygiene",
                    "MEDIUM",
                    "LD_LIBRARY_PATH_CWD",
                    f"LD_LIBRARY_PATH={ld!r} contains empty or relative segment (enables CWD dlopen hijack!)",
                    "env:LD_LIBRARY_PATH",
                )
            )
    if pyp:
        parts = pyp.split(":")
        if any(p == "" or p == "." or not p.startswith("/") for p in parts):
            findings.append(
                Finding(
                    "env_hygiene",
                    "MEDIUM",
                    "PYTHONPATH_CWD",
                    f"PYTHONPATH={pyp!r} contains empty or relative segment (enables CWD module hijack!)",
                    "env:PYTHONPATH",
                )
            )
    return findings, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline supply-chain & .venv integrity verifier (CPU-only)")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--venv", type=Path, default=None, help="Path to virtualenv (default: <repo-root>/.venv)")
    ap.add_argument(
        "--integrity-only",
        action="store_true",
        help="Run only critical tamper/hook/lock-hash integrity gates (uv_lock, startup_hooks, record_integrity, git_hooks)",
    )
    ap.add_argument(
        "--skip-record-hash",
        action="store_true",
        help="Skip per-file SHA256 verification of .dist-info/RECORD (faster, NOT recommended for CI/pre-flight)",
    )
    ap.add_argument("--json", dest="json_out", type=str, default="", help="Write JSON report to path (or '-' for stdout)")
    ap.add_argument("--max-findings", type=int, default=40, help="Max findings printed per check")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    repo_root = args.repo_root.resolve()
    venv_dir = (args.venv if args.venv is not None else (repo_root / ".venv")).resolve()
    sp = find_site_packages(venv_dir)

    all_findings: list[Finding] = []
    all_stats: dict[str, Any] = {}

    f1, lock_map, s1 = check_uv_lock(repo_root)
    all_findings.extend(f1)
    all_stats["uv_lock"] = s1

    f2, s2 = check_startup_hooks(repo_root, venv_dir, sp)
    all_findings.extend(f2)
    all_stats["startup_hooks"] = s2

    f3, s3 = check_record_integrity(sp, skip_hash=args.skip_record_hash)
    all_findings.extend(f3)
    all_stats["record_integrity"] = s3

    f4, s4 = check_git_hooks(repo_root)
    all_findings.extend(f4)
    all_stats["git_hooks"] = s4

    if not args.integrity_only:
        f5, s5 = check_venv_drift(repo_root, sp, lock_map)
        all_findings.extend(f5)
        all_stats["venv_drift"] = s5

        f6, s6 = check_pyproject(repo_root)
        all_findings.extend(f6)
        all_stats["pyproject"] = s6

        f7, s7 = check_code_static(repo_root)
        all_findings.extend(f7)
        all_stats["code_static"] = s7

        f8, s8 = check_env_hygiene()
        all_findings.extend(f8)
        all_stats["env_hygiene"] = s8

    elapsed = time.perf_counter() - t0
    sev_counts = {s: 0 for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}
    for f in all_findings:
        sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1

    if sev_counts["CRITICAL"] > 0:
        exit_code = 2
    elif sev_counts["HIGH"] > 0 or sev_counts["MEDIUM"] > 0:
        exit_code = 1
    else:
        exit_code = 0

    report = {
        "repo_root": str(repo_root),
        "venv": str(venv_dir),
        "mode": "integrity-only" if args.integrity_only else "full",
        "elapsed_s": round(elapsed, 3),
        "exit_code": exit_code,
        "severity_counts": sev_counts,
        "stats": all_stats,
        "findings": [asdict(f) for f in all_findings],
    }

    if args.json_out == "-":
        print(json.dumps(report, indent=2))
        return exit_code
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Human-readable report
    mode_lbl = "INTEGRITY-ONLY" if args.integrity_only else "FULL AUDIT"
    print(f"=== Supply-Chain Verifier ({mode_lbl}) [{elapsed:.2f}s] ===")
    print(f"Repo: {repo_root} | Venv: {venv_dir}")
    print(
        f"Stats: lock_pkgs={s1['locked_packages']} lock_hashes={s1['artifact_hashes']} "
        f"record_hashed={s3['files_hashed']}/{s3['record_rows']} pth={s2['pth_files']} "
        f"untracked_sp={s2['untracked_site_files']} git_dirs={s4['git_dirs_scanned']}"
    )
    if not args.integrity_only:
        print(
            f"Policy: installed={all_stats['venv_drift']['installed_dists']} "
            f"drift={all_stats['venv_drift']['drift_pkgs']} "
            f"unpinned_pyproject={all_stats['pyproject']['unpinned_deps']} "
            f"py_scanned={all_stats['code_static']['py_files_scanned']}"
        )
    print(
        f"Findings: CRITICAL={sev_counts['CRITICAL']} HIGH={sev_counts['HIGH']} "
        f"MEDIUM={sev_counts['MEDIUM']} LOW={sev_counts['LOW']}"
    )

    by_check: dict[str, list[Finding]] = {}
    for f in all_findings:
        by_check.setdefault(f.check, []).append(f)

    for chk, flist in by_check.items():
        print(f"\n[{chk}] ({len(flist)} finding(s))")
        for f in flist[: args.max_findings]:
            loc = f" @ {f.location}" if f.location else ""
            print(f"  [{f.severity:8s}] {f.code}: {f.message}{loc}")
        if len(flist) > args.max_findings:
            print(f"  ... ({len(flist) - args.max_findings} more omitted)")

    if exit_code == 0:
        print("\nRESULT: PASS (exit 0)")
    elif exit_code == 2:
        print("\nRESULT: FAIL - CRITICAL INTEGRITY/TAMPERING VIOLATION (exit 2)")
    else:
        print("\nRESULT: FAIL - HARDENING/POLICY VIOLATION (exit 1)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
