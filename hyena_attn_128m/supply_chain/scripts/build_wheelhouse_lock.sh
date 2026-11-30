#!/usr/bin/env bash
# Offline Hash-Verified Wheelhouse Builder & Installer Workflow (STAGED — run only during maintenance windows).
#
# Purpose:
#   Eliminates runtime PyPI/PyTorch-index dependency confusion and unhashed installs by:
#     1. Downloading exact pinned wheels for the canonical 147-package cluster runtime into
#        /home/catid/distill_vos_env/wheelhouse/ (strictly on /home).
#     2. Copying verified local sm_120 CUDA wheels (apex, causal_conv1d, mamba_ssm) and verifying
#        their SHA-256 against /home/catid/distill_vos_env/supply_chain/pth_allowlist.json.
#     3. Generating a pip `--require-hashes` lockfile:
#        /home/catid/distill_vos_env/wheelhouse/requirements-wheelhouse-hashed.txt
#     4. Enabling air-gapped, hash-verified venv rebuilds across all 6 hosts:
#        pip install --require-hashes --no-deps --no-index \
#            --find-links /home/catid/distill_vos_env/wheelhouse \
#            -r /home/catid/distill_vos_env/wheelhouse/requirements-wheelhouse-hashed.txt
#
# Usage:
#   build_wheelhouse_lock.sh --download      # Populate wheelhouse & emit SHA-256 lockfile
#   build_wheelhouse_lock.sh --verify        # Verify all wheelhouse SHA-256 digests offline
#   build_wheelhouse_lock.sh --install-cmd   # Print exact offline install command (dry-run)

set -euo pipefail

SC_DIR="/home/catid/distill_vos_env/supply_chain"
WHEELHOUSE_DIR="${WHEELHOUSE_DIR:-/home/catid/distill_vos_env/wheelhouse}"
LOCAL_WHEELS_DIR="${LOCAL_WHEELS_DIR:-/home/catid/multidim/wheels}"
VENV_PY="${VENV_PY:-/home/catid/multidim_env/venv/bin/python}"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu132"
TMP_ROOT="/home/catid/distill_vos_env/tmp"

export TMPDIR="$TMP_ROOT"
export TEMP="$TMP_ROOT"
export TMP="$TMP_ROOT"
export PIP_CACHE_DIR="/home/catid/multidim_env/cache/pip"
export PYTHONNOUSERSITE=1

MODE="${1:---install-cmd}"

mkdir -p "$TMP_ROOT"

case "$MODE" in
  --download)
    mkdir -p "$WHEELHOUSE_DIR"
    echo "[wheelhouse] Copying verified local sm_120 CUDA wheels into $WHEELHOUSE_DIR..."
    cp -n "$LOCAL_WHEELS_DIR"/*.whl "$WHEELHOUSE_DIR"/

    # Split torch/cu132 wheels from PyPI wheels to avoid --extra-index-url dependency confusion!
    TORCH_SPEC="$TMP_ROOT/wheelhouse_torch.$$.txt"
    PYPI_SPEC="$TMP_ROOT/wheelhouse_pypi.$$.txt"
    trap 'rm -f "$TORCH_SPEC" "$PYPI_SPEC"' EXIT

    "$VENV_PY" - "$SC_DIR/requirements-lock.txt" "$TORCH_SPEC" "$PYPI_SPEC" <<'PY'
import sys
from pathlib import Path

lock_p, torch_out, pypi_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
skip = {"nvsubquadratic", "apex", "causal-conv1d", "mamba-ssm"}
torch_lines, pypi_lines = [], []
for raw in lock_p.read_text(encoding="utf-8").splitlines():
    line = raw.split("#", 1)[0].strip()
    if not line or "==" not in line:
        continue
    name, ver = line.split("==", 1)
    norm = name.strip().lower().replace("_", "-")
    if norm in skip:
        continue
    if "+cu" in ver:
        torch_lines.append(f"{norm}=={ver}")
    else:
        pypi_lines.append(f"{norm}=={ver}")
torch_out.write_text("\n".join(torch_lines) + "\n", encoding="utf-8")
pypi_out.write_text("\n".join(pypi_lines) + "\n", encoding="utf-8")
PY

    echo "[wheelhouse] Downloading cu132 wheels strictly from PyTorch index (--no-deps)..."
    "$VENV_PY" -m pip download --no-deps --only-binary=:all: \
      --index-url "$TORCH_INDEX_URL" \
      --dest "$WHEELHOUSE_DIR" \
      -r "$TORCH_SPEC"

    echo "[wheelhouse] Downloading pure-PyPI wheels strictly from PyPI (--no-deps)..."
    "$VENV_PY" -m pip download --no-deps --only-binary=:all: \
      --index-url "https://pypi.org/simple" \
      --dest "$WHEELHOUSE_DIR" \
      -r "$PYPI_SPEC"

    echo "[wheelhouse] Generating --require-hashes lockfile..."
    "$VENV_PY" - "$WHEELHOUSE_DIR" "$SC_DIR/pth_allowlist.json" <<'PY'
import hashlib, json, os, re, sys
from pathlib import Path

wdir = Path(sys.argv[1])
allow = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
expected_local = allow["allowed_local_wheels_sha256"]

entries = []
for whl in sorted(wdir.glob("*.whl")):
    h = hashlib.sha256()
    with whl.open("rb") as fh:
        while True:
            ch = fh.read(1 << 20)
            if not ch:
                break
            h.update(ch)
    digest = h.hexdigest()
    if whl.name in expected_local:
        assert digest == expected_local[whl.name], (
            f"SHA-256 mismatch for local wheel {whl.name}: got {digest}, expected {expected_local[whl.name]}"
        )
    parts = whl.name.split("-")
    pkg = parts[0].lower().replace("_", "-")
    ver = parts[1]
    entries.append((pkg, ver, whl.name, digest))

lines = [
    "# Auto-generated offline wheelhouse lockfile for pip --require-hashes --no-deps --no-index",
    f"# Wheel count: {len(entries)}",
    "",
]
for pkg, ver, fname, digest in entries:
    lines.append(f"{pkg}=={ver} \\")
    lines.append(f"    --hash=sha256:{digest}  # {fname}")

out_p = wdir / "requirements-wheelhouse-hashed.txt"
tmp_p = wdir / f".requirements-wheelhouse-hashed.txt.tmp.{os.getpid()}"
tmp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
os.replace(tmp_p, out_p)
print(f"[wheelhouse] Wrote {out_p} ({len(entries)} hashed wheels)")
PY
    ;;

  --verify)
    HASHED_LOCK="$WHEELHOUSE_DIR/requirements-wheelhouse-hashed.txt"
    if [[ ! -f "$HASHED_LOCK" ]]; then
      echo "ERROR: $HASHED_LOCK not found; run --download first." >&2
      exit 1
    fi
    "$VENV_PY" - "$WHEELHOUSE_DIR" "$HASHED_LOCK" <<'PY'
import hashlib, re, sys
from pathlib import Path

wdir = Path(sys.argv[1])
text = Path(sys.argv[2]).read_text(encoding="utf-8")
pairs = re.findall(r"--hash=sha256:([0-9a-f]{64})\s+#\s+(\S+\.whl)", text)
assert pairs, "No hashed wheels found in lockfile"
for expected, fname in pairs:
    p = wdir / fname
    assert p.is_file(), f"Missing wheel in wheelhouse: {p}"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            ch = fh.read(1 << 20)
            if not ch:
                break
            h.update(ch)
    actual = h.hexdigest()
    assert actual == expected, f"TAMPER/CORRUPTION on {fname}: actual={actual} expected={expected}"
print(f"WHEELHOUSE_VERIFY_OK: {len(pairs)} wheels SHA-256 verified in {wdir}")
PY
    ;;

  --install-cmd)
    cat <<EOF
# Air-gapped, hash-verified cluster venv rebuild workflow (zero PyPI network access):
#
# 1. Install all 146 pinned wheels with strict SHA-256 verification:
/home/catid/multidim_env/venv/bin/python -m pip install \\
    --require-hashes \\
    --no-deps \\
    --no-index \\
    --find-links "$WHEELHOUSE_DIR" \\
    -r "$WHEELHOUSE_DIR/requirements-wheelhouse-hashed.txt"
#
# 2. Verify and install editable nvSubquadratic pinned to exact commit SHA:
git -C /home/catid/multidim/nvSubquadratic rev-parse HEAD  # must equal 095cbc8bca9c96db8611acd3881455a5a64da417
/home/catid/multidim_env/venv/bin/python -m pip install \\
    --no-build-isolation \\
    --no-deps \\
    -e /home/catid/multidim/nvSubquadratic
#
# 3. Verify environment integrity with CPU hygiene test:
CUDA_VISIBLE_DEVICES="" /home/catid/multidim_env/venv/bin/pytest -q tests/test_supply_chain_hygiene.py
EOF
    ;;

  *)
    echo "Usage: $0 [--download|--verify|--install-cmd]" >&2
    exit 2
    ;;
esac
