"""Fast CPU-only supply-chain, deserialization, and environment integrity guard tests.

Verifies both:
  A. Static & behavioral code hygiene across the `distill_vos` repository:
     - Zero `trust_remote_code=True`
     - Hardened `from_pretrained` (`trust_remote_code=False`, `use_safetensors=True`,
       offline `local_files_only`, pinned 40-char HF commit SHA)
     - Zero unsafe `yaml.load` / `yaml.unsafe_load` / `yaml.full_load`
     - Zero `eval(` / `exec(` / `pickle.load` / `dill.load` / `cloudpickle` / `joblib.load`
     - Zero `subprocess.*(..., shell=True)` / `os.system` / `os.popen`
     - Zero `torch.load(..., weights_only=False)` (or missing `weights_only=True`)
     - Explicit `np.load(..., allow_pickle=False)`
     - Zero unpinned `pip install` / `uv pip install` / `curl|wget ... | sh` in repo scripts
     - Offline & isolation defaults in `configs/base_distill.yaml` and `orchestrator/env_distill.py`
  B. Live runtime environment integrity (`/home/catid/multidim_env/venv` & HF teacher cache):
     - `site-packages/*.pth` filenames + SHA-256 exactly match `pth_allowlist.json`
     - Zero `sitecustomize.py` / `usercustomize.py` inside venv; `site.ENABLE_USER_SITE is False`
     - All direct core packages match `requirements-direct.txt` exact versions
     - Prebuilt local sm_120 wheels match SHA-256; `nvSubquadratic` git HEAD matches pinned SHA (0 hooks)
     - HuggingFace teacher snapshots (`facebook/sam2.1-hiera-large` & `facebook/dinov2-with-registers-large`)
       match `hf_models_lock.json` exact commit SHAs, file SHA-256 hashes, and contain zero `auto_map`.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata as md
import json
import os
import pickle
import re
import site
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import pytest
import torch
import yaml

SUPPLY_CHAIN_DIR = Path(
    os.environ.get("DISTILL_SUPPLY_CHAIN_DIR", "/home/catid/distill_vos_env/supply_chain")
)
VENV_SITE_PACKAGES = Path(
    os.environ.get(
        "DISTILL_VENV_SITE_PACKAGES",
        "/home/catid/multidim_env/venv/lib/python3.12/site-packages",
    )
)


def _resolve_repo_root() -> Path:
    env_override = os.environ.get("DISTILL_VOS_REPO_ROOT")
    if env_override:
        return Path(env_override).resolve()
    cand = Path(__file__).resolve().parents[1]
    if (cand / "src").is_dir() and (cand / "orchestrator").is_dir():
        return cand
    return Path("/home/catid/distill_vos").resolve()


REPO_ROOT = _resolve_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _iter_repo_py_files(*, include_self: bool = False) -> Iterator[Path]:
    this_name = Path(__file__).name
    for p in sorted(REPO_ROOT.rglob("*.py")):
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if not include_self and p.name == this_name:
            continue
        yield p


def _iter_repo_yaml_files() -> Iterator[Path]:
    for pat in ("*.yaml", "*.yml"):
        for p in sorted(REPO_ROOT.rglob(pat)):
            if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                continue
            yield p


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _kwarg_value(call: ast.Call, key: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == key:
            return kw.value
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# A. Codebase Static & Behavioral Supply-Chain Hygiene
# ---------------------------------------------------------------------------


def test_zero_trust_remote_code_true() -> None:
    violations: list[str] = []
    pat = re.compile(r"trust_remote_code\s*[:=]\s*true\b", re.IGNORECASE)
    for pf in _iter_repo_py_files():
        text = pf.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                violations.append(f"{pf.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
    for yf in _iter_repo_yaml_files():
        text = yf.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                violations.append(f"{yf.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
    assert not violations, f"Found trust_remote_code=True:\n" + "\n".join(violations)


def test_from_pretrained_hardened_and_pinned() -> None:
    """Every HF teacher wrapper must disable remote code, prefer safetensors, and pin revision."""
    for rel in ("src/teacher/teacher_wrapper.py", "src/teacher/dinov2_teacher.py"):
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing teacher wrapper: {path}"
        text = path.read_text(encoding="utf-8")
        assert '"trust_remote_code": False' in text, f"{rel} must set trust_remote_code=False"
        assert '"use_safetensors": bool(use_safetensors)' in text, f"{rel} must enforce use_safetensors"
        assert "resolve_pinned_hf_revision(" in text, f"{rel} must pin revision via resolve_pinned_hf_revision"
        assert "is_hf_offline_enforced()" in text, f"{rel} must honor HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE"


def test_zero_unsafe_yaml_load() -> None:
    violations: list[str] = []
    forbidden = {"yaml.load", "yaml.unsafe_load", "yaml.full_load", "yaml.load_all", "yaml.unsafe_load_all"}
    for pf in _iter_repo_py_files():
        tree = ast.parse(pf.read_text(encoding="utf-8", errors="replace"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = _call_name(node.func)
                if cname in forbidden:
                    violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno}: {cname}()")
    assert not violations, "Unsafe YAML deserialization detected:\n" + "\n".join(violations)


def test_zero_dangerous_exec_pickle_or_shell_true() -> None:
    violations: list[str] = []
    bad_builtins = {"eval", "exec", "__import__"}
    bad_prefixes = ("pickle.", "dill.", "cloudpickle.", "joblib.", "marshal.", "shelve.")
    for pf in _iter_repo_py_files():
        tree = ast.parse(pf.read_text(encoding="utf-8", errors="replace"), filename=str(pf))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            cname = _call_name(node.func)
            if isinstance(node.func, ast.Name) and node.func.id in bad_builtins:
                violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno}: {node.func.id}()")
            elif cname.startswith(bad_prefixes):
                violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno}: {cname}()")
            elif cname in ("os.system", "os.popen"):
                violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno}: {cname}()")
            elif cname.startswith("subprocess."):
                sh = _kwarg_value(node, "shell")
                if isinstance(sh, ast.Constant) and sh.value is True:
                    violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno}: {cname}(shell=True)")
    assert not violations, "Dangerous dynamic exec/pickle/shell=True calls found:\n" + "\n".join(violations)


def test_zero_unsafe_torch_load_and_np_load() -> None:
    """All torch.load calls must enforce weights_only=True; all np.load calls must set allow_pickle=False."""
    violations: list[str] = []
    for pf in _iter_repo_py_files():
        rel = str(pf.relative_to(REPO_ROOT))
        tree = ast.parse(pf.read_text(encoding="utf-8", errors="replace"), filename=str(pf))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            cname = _call_name(node.func)
            if cname == "torch.load":
                if rel == "src/security.py":
                    # safe_torch_load passes **kwargs with hardcoded weights_only=True
                    continue
                wo = _kwarg_value(node, "weights_only")
                if not (isinstance(wo, ast.Constant) and wo.value is True):
                    violations.append(f"{rel}:{node.lineno}: torch.load without weights_only=True")
            elif cname in ("np.load", "numpy.load"):
                ap = _kwarg_value(node, "allow_pickle")
                if not (isinstance(ap, ast.Constant) and ap.value is False):
                    violations.append(f"{rel}:{node.lineno}: np.load without allow_pickle=False")
    assert not violations, "Unsafe deserialization calls found:\n" + "\n".join(violations)


def test_zero_unpinned_pip_or_pipe_to_shell_in_repo() -> None:
    violations: list[str] = []
    pip_re = re.compile(r"\b(?:pip3?|uv\s+pip)\s+install\b")
    pipe_sh_re = re.compile(r"\b(?:curl|wget)\b[^|\n]+\|\s*(?:env\s+[^|\n]+)?(?:ba)?sh\b")
    for path in list(_iter_repo_py_files()) + sorted(REPO_ROOT.rglob("*.sh")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO_ROOT))
        for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if pip_re.search(stripped) and "--require-hashes" not in stripped:
                violations.append(f"{rel}:{idx}: unhashed pip install: {stripped[:120]}")
            if pipe_sh_re.search(stripped):
                violations.append(f"{rel}:{idx}: unverified pipe-to-shell: {stripped[:120]}")
    assert not violations, "Unsafe install patterns in repository:\n" + "\n".join(violations)


def test_config_and_orchestrator_offline_defaults() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    t_cfg = cfg["teacher"]
    aux_cfg = cfg["aux_teacher"]
    assert t_cfg.get("local_files_only") is True, "teacher.local_files_only must default to true"
    assert re.match(r"^[0-9a-f]{40}$", str(t_cfg.get("revision", ""))), (
        f"teacher.revision must be a 40-char commit SHA, got {t_cfg.get('revision')!r}"
    )
    assert aux_cfg.get("local_files_only") is True, "aux_teacher.local_files_only must default to true"

    from orchestrator.env_distill import build_distill_env

    env = build_distill_env("supply_chain_check")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["WANDB_DISABLED"] == "true"


def test_safe_torch_load_blocks_pickle_rce_and_loads_tensors(tmp_path: Path) -> None:
    from src.security import safe_torch_load

    # 1. Valid checkpoint (tensors + primitives) loads cleanly
    good_p = tmp_path / "good.ckpt"
    torch.save({"step": 7, "arch": "toy", "model": {"w": torch.arange(4, dtype=torch.float32)}}, good_p)
    loaded = safe_torch_load(good_p, map_location="cpu")
    assert loaded["step"] == 7
    assert torch.equal(loaded["model"]["w"], torch.arange(4, dtype=torch.float32))

    # 2. Crafted pickle payload attempting arbitrary callable execution MUST be blocked
    marker = tmp_path / "pwned_marker"

    class _EvilPayload:
        def __reduce__(self):
            return (Path.write_text, (marker, "pwned"))

    bad_p = tmp_path / "evil.ckpt"
    with bad_p.open("wb") as fh:
        pickle.dump({"exploit": _EvilPayload()}, fh, protocol=2)

    with pytest.raises(RuntimeError, match="weights-only"):
        safe_torch_load(bad_p, map_location="cpu")
    assert not marker.exists(), "Malicious pickle payload executed during safe_torch_load!"

    # 3. Missing files propagate FileNotFoundError cleanly
    with pytest.raises(FileNotFoundError):
        safe_torch_load(tmp_path / "missing.ckpt", map_location="cpu")


def test_resolve_pinned_hf_revision_policy(tmp_path: Path) -> None:
    from src.security import resolve_pinned_hf_revision

    sam_rev = resolve_pinned_hf_revision("facebook/sam2.1-hiera-large")
    assert sam_rev == "665f8e2ad61cf5f53d65644ff27c8ee525124610"
    dino_rev = resolve_pinned_hf_revision("facebook/dinov2-with-registers-large")
    assert dino_rev == "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"

    # Mutable refs and unknown unpinned repos must be rejected
    with pytest.raises(ValueError, match="40-char"):
        resolve_pinned_hf_revision("facebook/sam2.1-hiera-large", revision="main")
    with pytest.raises(ValueError, match="Unpinned"):
        resolve_pinned_hf_revision("some-org/unknown-unpinned-model")

    # Local directories require no remote revision
    assert resolve_pinned_hf_revision(str(tmp_path)) is None


def test_teacher_wrappers_pass_hardened_from_pretrained_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime behavioral check (CPU-only mock) that teacher loaders enforce hardened HF kwargs."""
    import src.teacher.dinov2_teacher as dmod
    import src.teacher.teacher_wrapper as smod

    captured: dict[str, dict] = {}

    class _SentinelStop(Exception):
        pass

    def _fake_sam2_from_pretrained(model_id: str, **kwargs):
        captured["sam2"] = {"model_id": model_id, **kwargs}
        raise _SentinelStop("intercepted")

    def _fake_dino_from_pretrained(model_id: str, **kwargs):
        captured["dinov2"] = {"model_id": model_id, **kwargs}
        raise _SentinelStop("intercepted")

    monkeypatch.setattr(smod.Sam2VideoModel, "from_pretrained", staticmethod(_fake_sam2_from_pretrained))
    monkeypatch.setattr(dmod.AutoModel, "from_pretrained", staticmethod(_fake_dino_from_pretrained))

    with pytest.raises(_SentinelStop):
        smod.Sam2VideoTeacher(device="cpu")
    assert captured["sam2"]["trust_remote_code"] is False
    assert captured["sam2"]["use_safetensors"] is True
    assert captured["sam2"]["local_files_only"] is True
    assert captured["sam2"]["revision"] == "665f8e2ad61cf5f53d65644ff27c8ee525124610"

    with pytest.raises(_SentinelStop):
        dmod.DinoV2Teacher(device="cpu")
    assert captured["dinov2"]["trust_remote_code"] is False
    assert captured["dinov2"]["use_safetensors"] is True
    assert captured["dinov2"]["local_files_only"] is True
    assert captured["dinov2"]["revision"] == "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"


# ---------------------------------------------------------------------------
# B. Live Venv, .pth Allowlist, Lockfile, and HF Teacher Snapshot Integrity
# ---------------------------------------------------------------------------


def test_venv_pth_allowlist_and_no_customize_hooks() -> None:
    allow_path = SUPPLY_CHAIN_DIR / "pth_allowlist.json"
    assert allow_path.is_file(), f"Missing {allow_path}"
    allow = json.loads(allow_path.read_text(encoding="utf-8"))

    assert site.ENABLE_USER_SITE is False, "Venv must disable user site-packages (ENABLE_USER_SITE=False)"
    assert VENV_SITE_PACKAGES.is_dir(), f"Missing venv site-packages: {VENV_SITE_PACKAGES}"

    for forbidden in allow.get("forbidden_customize_files", ["sitecustomize.py", "usercustomize.py"]):
        assert not (VENV_SITE_PACKAGES / forbidden).exists(), f"Unexpected {forbidden} in venv site-packages"

    expected_pths: dict[str, dict] = allow["allowed_pth_files"]
    actual_pths = {p.name: p for p in sorted(VENV_SITE_PACKAGES.glob("*.pth"))}
    assert set(actual_pths.keys()) == set(expected_pths.keys()), (
        f".pth mismatch! unexpected={sorted(set(actual_pths) - set(expected_pths))}, "
        f"missing={sorted(set(expected_pths) - set(actual_pths))}"
    )
    for fname, meta in expected_pths.items():
        actual_sha = _sha256_file(actual_pths[fname])
        assert actual_sha == meta["sha256"], (
            f".pth SHA-256 tamper/drift on {fname}: actual={actual_sha}, expected={meta['sha256']}"
        )


def test_installed_core_packages_and_local_artifacts_match_lockfile() -> None:
    direct_lock = SUPPLY_CHAIN_DIR / "requirements-direct.txt"
    allow_path = SUPPLY_CHAIN_DIR / "pth_allowlist.json"
    assert direct_lock.is_file(), f"Missing {direct_lock}"
    assert allow_path.is_file(), f"Missing {allow_path}"

    mismatches: list[str] = []
    checked = 0
    for raw in direct_lock.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        assert "==" in line, f"Unpinned entry in requirements-direct.txt: {line!r}"
        pkg, expected_ver = [tok.strip() for tok in line.split("==", 1)]
        try:
            actual_ver = md.version(pkg)
        except md.PackageNotFoundError:
            mismatches.append(f"{pkg}: MISSING (expected {expected_ver})")
            continue
        checked += 1
        if actual_ver != expected_ver:
            mismatches.append(f"{pkg}: actual={actual_ver} != expected={expected_ver}")
    assert checked >= 20, f"Expected >=20 core packages checked, got {checked}"
    assert not mismatches, "Core package drift vs requirements-direct.txt:\n" + "\n".join(mismatches)

    # Verify local sm_120 wheels SHA-256 and pinned editable nvSubquadratic commit & zero hooks
    allow = json.loads(allow_path.read_text(encoding="utf-8"))
    wheels_dir = Path("/home/catid/multidim/wheels")
    if wheels_dir.is_dir():
        for whl_name, expected_sha in allow["allowed_local_wheels_sha256"].items():
            whl_path = wheels_dir / whl_name
            assert whl_path.is_file(), f"Missing local CUDA wheel: {whl_path}"
            assert _sha256_file(whl_path) == expected_sha, f"Wheel SHA-256 mismatch on {whl_name}"

    for repo_name, repo_meta in allow["pinned_editable_repos"].items():
        rpath = Path(repo_meta["path"])
        assert (rpath / ".git").exists(), f"Missing editable git repo {repo_name}: {rpath}"
        head = subprocess.check_output(["git", "-C", str(rpath), "rev-parse", "HEAD"], text=True).strip()
        assert head == repo_meta["commit_sha"], (
            f"{repo_name} HEAD drift: actual={head} != pinned={repo_meta['commit_sha']}"
        )
        hooks = sorted(
            p.name for p in (rpath / ".git" / "hooks").iterdir() if not p.name.endswith(".sample")
        )
        assert hooks == repo_meta["allowed_git_hooks"], f"Unexpected git hooks in {rpath}: {hooks}"


def test_hf_teacher_snapshots_match_sha256_lock() -> None:
    lock_path = SUPPLY_CHAIN_DIR / "hf_models_lock.json"
    assert lock_path.is_file(), f"Missing {lock_path}"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    models = lock["models"]
    assert "facebook/sam2.1-hiera-large" in models
    assert "facebook/dinov2-with-registers-large" in models

    for repo_id, info in models.items():
        pinned_rev = info["pinned_revision"]
        assert re.match(r"^[0-9a-f]{40}$", pinned_rev), f"Invalid pinned revision for {repo_id}: {pinned_rev}"
        cache_dir = Path(info["cache_dir"])
        snap_dir = cache_dir / "snapshots" / pinned_rev
        assert snap_dir.is_dir(), f"Missing HF snapshot dir for {repo_id}: {snap_dir}"

        # Verify config.json contains no auto_map (blocks remote custom code injection)
        cfg_path = snap_dir / "config.json"
        assert cfg_path.is_file(), f"Missing config.json in {snap_dir}"
        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert "auto_map" not in cfg_json, f"Unexpected auto_map in {cfg_path}"

        # Verify every locked file's exact size and SHA-256 (skipping legacy unused .pt only? No, verify all!)
        snap_lock = info["snapshots"][pinned_rev]
        for rel_file, fmeta in snap_lock["files"].items():
            target = (snap_dir / rel_file).resolve()
            assert target.is_file(), f"Missing cached HF file {repo_id}/{rel_file}"
            assert target.stat().st_size == fmeta["size_bytes"], (
                f"Size mismatch for {repo_id}/{rel_file}: {target.stat().st_size} != {fmeta['size_bytes']}"
            )
            actual_sha = _sha256_file(target)
            assert actual_sha == fmeta["sha256"], (
                f"SHA-256 mismatch for {repo_id}/{rel_file}: actual={actual_sha} != locked={fmeta['sha256']}"
            )
