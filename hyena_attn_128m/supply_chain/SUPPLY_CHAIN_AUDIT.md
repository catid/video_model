# Supply-Chain & Dependency Security Audit — 6-Host Blackwell VOS Distillation Cluster

- **Date**: 2026-11-30 (UTC)
- **Scope**: `/home/catid/multidim_env/venv`, `/home/catid/distill_vos/`, `/home/catid/distill_vos_env/cache/hf/`, `/home/catid/multidim/nvSubquadratic`, `/home/catid/multidim/scripts/bootstrap_env.sh`, `/home/catid/multidim/wheels/`, `/home/catid/distill_vos_env/video_model_repo`, `/home/catid/distill_vos_env/data/autolabel_video`, and all 6 cluster hosts (`foureyes`, `ripper`, `loki`, `work`, `acorn`, `cashew`).
- **Execution Mode**: Strictly CPU-only and strictly read-only against live code, live venv, live data, and GPUs. All reports, lockfiles, and staged patches are isolated under `/home/catid/distill_vos_env/supply_chain/`.

---

## 1. Executive Summary

| Check Domain | Result | Summary |
|---|---|---|
| **Active Compromise / Tampering (P0)** | **0 found** | 49,352/49,352 hashed RECORD files verified (2 benign `nvidia/__init__.py` overlaps explained); 0 rogue `.pth`, 0 venv `*customize.py`, 0 unowned `site-packages` or `venv/bin` files, 0 malicious git hooks. |
| **HuggingFace Teacher Cache Integrity** | **PASS (6/6 hosts)** | Both `facebook/sam2.1-hiera-large` (`665f8e2a...`) and `facebook/dinov2-with-registers-large` (`e4c89a4e...`) are 100% first-hop blob-hash verified and bit-identical across all 6 hosts; 0 `auto_map` entries. |
| **6-Host Cluster Parity** | **DRIFT (P2)** | All 5 remote hosts (`ripper`, `loki`, `work`, `acorn`, `cashew`) are **100% package-identical (147 pkgs, 0 diffs)**; `foureyes` has **229 pkgs** (+82 dev/notebook extras) and 2 version diffs (`fsspec`, `packaging`). All 28 direct core packages are **100% identical across all 6 hosts**. |
| **Codebase Deserialization & Hub Loading** | **3 P1 gaps (PATCH STAGED)** | 20 `torch.load(..., weights_only=False)` calls despite 10/10 checkpoints passing `weights_only=True`; unpinned/unhardened HF `.from_pretrained()` / `snapshot_download()` defaults; unpinned/unhashed `bootstrap_env.sh` + `curl \| sh`. |
| **Staged Hardening Verification** | **13/13 + 6/6 PASS** | `staged/wave22_supply_chain.patch` dry-runs cleanly (0 rejects) against live `/home/catid/distill_vos`; all 13 CPU hygiene tests + 6 orchestrator tests pass on a shadow patched copy; negative run catches all 6 pre-patch gaps. |

---

## 2. Environment & SBOM Audit (`/home/catid/multidim_env/venv`)

Full machine-readable SBOM: [`sbom_multidim_venv.json`](/home/catid/distill_vos_env/supply_chain/sbom_multidim_venv.json)

### 2.1 Package & `.dist-info/RECORD` Integrity (`foureyes` baseline)
- **Python**: `3.12.3` (`/home/catid/multidim_env/venv/pyvenv.cfg`: `include-system-site-packages = false`, verified `site.ENABLE_USER_SITE == False`).
- **Installed packages**: `229` total on `foureyes`; `229/229` contain `.dist-info/RECORD` (`0` missing RECORD).
- **RECORD file hash verification**: `71,374` entries inspected; `49,352` hashed files verified OK; `0` missing files; `0` unhashed non-`.pyc` files; `558` native `.so` files accounted for.
- **Unowned files**: `0` unowned top-level entries in `site-packages/`; `0` unowned binaries/scripts in `venv/bin/`.
- **2 RECORD mismatches (100% benign shared-namespace overlap)**:
  - `nvidia-nvjpeg2k-cu13==0.12.0.58` and `nvidia-nvtiff-cu13==0.9.0.86` ship an empty 0-byte `nvidia/__init__.py` (`sha256=47DEQpj8...`).
  - `nvidia-nvimgcodec-cu13==0.7.0.11` ships a standard 750-byte Apache-2.0 NVIDIA `pkgutil.extend_path` namespace `nvidia/__init__.py` (`sha256=cvDDd6aZ...`), which overwrote the 0-byte file during install. Verified byte-for-byte against `nvidia_nvimgcodec_cu13-0.7.0.11.dist-info/RECORD`.
- **Provenance of lesser-known packages verified**:
  - `httpx2==2.16.2` & `httpcore2==2.16.2`: Official Pydantic Services / Tom Christie next-gen HTTP client (`https://github.com/pydantic/httpx2`), required by `huggingface_hub==2.4.0`.
  - `hf-xet==1.8.0`: Official HuggingFace Xet CAS client (`https://github.com/huggingface/xet-core`), required by `huggingface_hub==2.4.0`.
  - `cwevals==0.0.1b3`: CoreWeave/W&B evaluations library (`https://github.com/wandb/core`), required by `wandb==0.31.2`.
  - `venv/bin/run-iket`: Owned by `nvidia_cutlass_dsl_libs_base==4.8.1` (verified in RECORD).
  - `venv/bin/tiny-agents`: Owned by `huggingface_hub==2.4.0` (`huggingface_hub.inference._mcp.cli`).
  - `venv/bin/undill`: Owned by `dill==0.3.8` (required by `datasets==4.0.0` / `multiprocess`).

### 2.2 Local / VCS `direct_url.json` Installations (Identical Across All 6 Hosts)

| Package | Version | Type | Source / Pin | Exact SHA-256 / Commit |
|---|---|---|---|---|
| `apex` | `0.1` | Local wheel | `file:///home/catid/multidim/wheels/apex-0.1-cp312-cp312-linux_x86_64.whl` | `fa8999f3eb99c711f10ecef550d06ad372123e9ce38edff4c5f75cd1ebd6557b` |
| `causal_conv1d` | `1.7.0` | Local wheel | `file:///home/catid/multidim/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl` | `d748e91fe7c6138bd67930fc163482e4448f1adddbcdedf1bd997d404affa180` |
| `mamba_ssm` | `2.3.2.post1` | Local wheel | `file:///home/catid/multidim/wheels/mamba_ssm-2.3.2.post1-cp312-cp312-linux_x86_64.whl` | `dd3d30bd8622e85b2bb422cf67ab0b334bf78749f62d6f68d04b362f10870fa9` |
| `nvsubquadratic` | `0.2.0` | Editable dir | `file:///home/catid/multidim/nvSubquadratic` (`NVIDIA-BioNeMo/nvSubquadratic.git`) | `095cbc8bca9c96db8611acd3881455a5a64da417` (clean, 0 git hooks) |

### 2.3 Startup Hooks (`.pth` Allowlist & `*customize.py`)

Audited lockfile: [`pth_allowlist.json`](/home/catid/distill_vos_env/supply_chain/pth_allowlist.json).
All 4 `.pth` files execute Python code at interpreter startup (`import ...`) — the highest-risk Python supply-chain persistence vector — and are **SHA-256 identical across all 6 hosts**:

| Filename | Owner `.dist-info` | Bytes | SHA-256 | Purpose |
|---|---|---|---|---|
| `__editable__.nvsubquadratic-0.2.0.pth` | `nvsubquadratic-0.2.0.dist-info` | 99 | `29a9b240b69d7eaa11ce94db4d456c0344ab11f271375b50e51600e634b2ffd3` | Editable meta-path finder for `/home/catid/multidim/nvSubquadratic` |
| `a1_coverage.pth` | `coverage-7.17.5.dist-info` | 205 | `ef2ed06d19867ec669c09a804060666a9cd5e383af0a9d11aa2de79b77d448e8` | Standard `coverage.py` hook (no-op unless `COVERAGE_PROCESS_*` set) |
| `distutils-precedence.pth` | `setuptools-84.2.1.dist-info` | 151 | `2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224` | Standard `setuptools` `_distutils_hack` shim |
| `nvidia_cutlass_dsl_packages.pth` | `nvidia_cutlass_dsl-4.8.1.dist-info` | 116 | `cc710b99ddb3d76361a70461461d274212a979d00c381d821fce5bb3ad9cf246` | Registers `nvidia_cutlass_dsl/dsl_packages` on `sys.path` |

- Venv `sitecustomize.py` / `usercustomize.py`: **NONE** on any of the 6 hosts.
- System `/usr/lib/python3.12/sitecustomize.py` -> `/etc/python3.12/sitecustomize.py`: standard Ubuntu `apport_python_hook` only.

---

## 3. 6-Host Cluster Parity Matrix

Full raw snapshot: [`cluster_parity_6host.json`](/home/catid/distill_vos_env/supply_chain/cluster_parity_6host.json)

| Host | Python | Venv Pkgs | `.pth` Parity | `direct_url` Parity | Local Wheels SHA-256 | `nvSubquadratic` HEAD / Hooks | HF Cache SHA-256 | `~/.local` User Site | Drift vs Canonical 5-Host |
|---|---|---|---|---|---|---|---|---|---|
| **`foureyes`** | `3.12.3` | **229** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | `pypdf`, `segno` | **+82 dev/notebook pkgs; `fsspec` `2024.10.0` vs `2025.3.0`; `packaging` `26.4` vs `25.0`** |
| **`ripper`** | `3.12.3` | **147** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | 70+ stale pkgs (isolated from venv) | **0 diffs (canonical)** |
| **`loki`** | `3.12.3` | **147** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | empty | **0 diffs (canonical)** |
| **`work`** | `3.12.3` | **147** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | `axon.pth`, `yay.pth`, old `torch` (isolated from venv) | **0 diffs (canonical)** |
| **`acorn`** | `3.12.15` | **147** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | empty | **0 diffs (canonical; Py 3.12.15 via uv)** |
| **`cashew`** | `3.12.15` | **147** | PASS (4/4) | PASS (4/4) | PASS (3/3) | `095cbc8b...` / clean / 0 hooks | PASS (14/14 files) | empty | **0 diffs (canonical; Py 3.12.15 via uv)** |

Key parity takeaways:
1. All 5 remote hosts (`ripper`, `loki`, `work`, `acorn`, `cashew`) have **zero package drift** from one another (exact 147 packages).
2. All 28 direct core runtime/test packages in [`requirements-direct.txt`](/home/catid/distill_vos_env/supply_chain/requirements-direct.txt) are **100% version-identical across all 6 hosts**.
3. `work`'s `~/.local/lib/python3.12/site-packages/` contains `axon.pth` and `yay.pth` pointing to `/home/catid/reflex/...`, and `ripper`'s `~/.local/` contains 70+ stale packages. Because the venv sets `include-system-site-packages = false`, `site.ENABLE_USER_SITE` is `False` inside the venv; exporting `PYTHONNOUSERSITE=1` in `orchestrator/env_distill.py` extends that protection to any helper invoking system `python3`.

---

## 4. HuggingFace Teacher Integrity Lock

Full cryptographic lockfile: [`hf_models_lock.json`](/home/catid/distill_vos_env/supply_chain/hf_models_lock.json)

| Repo ID | Pinned Commit SHA | Primary Safe Weights (`model.safetensors`) | Size (Bytes) | `config.json` SHA-256 | Blob Check | Legacy Pickle Present |
|---|---|---|---|---|---|---|
| `facebook/sam2.1-hiera-large` | `665f8e2ad61cf5f53d65644ff27c8ee525124610` | `dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230` | `897,897,416` | `00446988cf4d617118d2d347eabe2c46aebed744628facdd540508be30b69ec3` | **9/9 verified** | `sam2.1_hiera_large.pt` (`2647878d...`, 898.1 MB — blocked by `use_safetensors=True`) |
| `facebook/dinov2-with-registers-large` | `e4c89a4e05589de9b3e188688a303d0f3c04d0f3` | `edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b` | `1,217,539,376` | `03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5` | **5/5 verified** | None |

- Both `config.json` files verified to contain **zero `auto_map` or custom code hooks**.
- All 14 files across both snapshots are **bit-identical on all 6 hosts**.

---

## 5. Codebase & Git Repository Audit

AST audit dump: [`codebase_audit.json`](/home/catid/distill_vos_env/supply_chain/codebase_audit.json) (52 Python files + 60+ YAML files scanned across `/home/catid/distill_vos/`).

### 5.1 Clean Categories Verified
- **YAML deserialization**: `13/13` calls use `yaml.safe_load`; `0` unsafe `yaml.load`/`unsafe_load`/`full_load`.
- **Dynamic code execution**: `0` `eval()`, `0` `exec()`, `0` `__import__()`, `0` `compile()`.
- **Arbitrary serializers**: `0` `pickle`, `dill`, `cloudpickle`, `joblib`, `marshal`, `shelve`.
- **Shell injection**: `0` `subprocess.*(..., shell=True)`, `0` `os.system()`, `0` `os.popen()`. All orchestrator SSH/bash command builders use `shlex.quote()`.
- **External `importlib` loads**: 4 files load local trusted modules from `/home/catid/edge_video/src/{metrics/vos_metrics.py,data/vos_dataset.py}` (audited clean).
- **Git hooks & submodules**:
  - `/home/catid/multidim/nvSubquadratic`: commit `095cbc8bca9c96db8611acd3881455a5a64da417`, 0 active hooks, no `.gitmodules`.
  - `/home/catid/distill_vos_env/video_model_repo`: commit `afdd8d21378ae7accce30796badea9be9c72f1fd`, 0 active hooks, no `.gitmodules`.
  - `/home/catid/distill_vos_env/data/autolabel_video`: commit `b1b396fc144c43b1ea44218d84562f1a2ae46063`, 4 hooks (`post-checkout`, `post-commit`, `post-merge`, `pre-push`) inspected and confirmed to be standard `git-lfs` wrappers only.

### 5.2 Prioritized Findings (P0–P3)

#### P0 — Critical / Active Compromise
- **None found.**

#### P1 — High-Priority Supply-Chain & Deserialization Gaps
1. **[P1-1] 20 `torch.load(..., weights_only=False)` calls across `distill_vos` (10 production + 10 test)**
   - **Locations**: `src/train_distill.py` (lines 270, 1081, 2398, 2427, 2950), `src/optim/model_soup.py` (357, 795, 886), `src/optim/ensemble_eval.py` (207), `src/optim/bench_train_opt.py` (452), and `src/optim/test_wave16..21_distill.py` (10 calls).
   - **Evidence**: Non-executing `pickletools` inspection of all 10 live `.ckpt` files (`best.ckpt` and `last.ckpt`) confirms they reference ONLY `torch._utils._rebuild_tensor_v2`, `torch.FloatStorage`, and `collections.OrderedDict`. All tested `best.ckpt` and `last.ckpt` files load cleanly with `weights_only=True`.
   - **Fix (staged in `wave22_supply_chain.patch`)**: Introduced `src/security.py:safe_torch_load()` enforcing `weights_only=True` (blocking crafted `__reduce__` RCE payloads while preserving `FileNotFoundError`), and migrated all 20 call sites.

2. **[P1-2] Unpinned HuggingFace model loads & unsafe defaults**
   - **Locations**:
     - `src/teacher/teacher_wrapper.py:265-300`: `Sam2VideoTeacher.__init__` defaulted `local_files_only=False` (ignoring `HF_HUB_OFFLINE` on direct instantiation), omitted `trust_remote_code=False`, omitted `use_safetensors=True` (despite legacy pickle `sam2.1_hiera_large.pt` coexisting in cache!), and omitted pinned `revision`.
     - `src/teacher/dinov2_teacher.py:94-120`: `DinoV2Teacher.__init__` defaulted `local_files_only=False`, omitted `trust_remote_code=False`, `use_safetensors=True`, and pinned `revision`.
     - `configs/base_distill.yaml:58-75`: `aux_teacher.local_files_only: false`; `teacher` omitted `local_files_only` and `revision`.
     - `orchestrator/launch_distill.py:578-579, 702`: `snapshot_download()` lacked pinned 40-char `revision`.
   - **Fix (staged in `wave22_supply_chain.patch`)**: Added `resolve_pinned_hf_revision()` rejecting mutable refs like `"main"`, hardened both teacher wrappers (`trust_remote_code=False`, `use_safetensors=True`, `local_files_only=True`, pinned 40-char `revision`), hardened `configs/base_distill.yaml`, and pinned `launch_distill.py` `sync-teacher` / `verify`.

3. **[P1-3] Unpinned, unhashed dependency bootstrap & pipe-to-shell in `/home/catid/multidim/scripts/bootstrap_env.sh`**
   - **Locations**:
     - Line 147: `curl -LsSf https://astral.sh/uv/install.sh | ... sh` (unverified remote script execution).
     - Line 196: `pip_run install --upgrade pip "setuptools>=77.0.3" wheel wheel-stub packaging ninja` (unpinned).
     - Lines 251–254: `pip_run install -c "$runtime_constraints" --extra-index-url "$TORCH_INDEX_URL" pyyaml psutil pytest pytest-cov scipy pandas matplotlib transformers` (unpinned PyPI installs mixed with `--extra-index-url`, exposing dependency confusion and silent malicious version pickup).
   - **Fix (staged in lockfiles + `scripts/build_wheelhouse_lock.sh`)**: Created exact pinned lockfiles (`requirements-lock.txt`, `requirements-direct.txt`, `requirements-local-wheels-hashed.txt`) and an air-gapped wheelhouse workflow under `/home/catid/distill_vos_env/wheelhouse/` that separates PyTorch cu132 and PyPI downloads (no `--extra-index-url`), generates SHA-256 hashes, and installs via `pip install --require-hashes --no-deps --no-index --find-links ...`.

#### P2 — Medium Defense-in-Depth & Drift Gaps
4. **[P2-1] 6-Host Venv Drift & Unused Attack Surface (`foureyes` 229 pkgs vs 147 pkgs on remote hosts)**
   - `foureyes` carries 82 extra packages (`jupyterlab`, `tornado`, `pyzmq`, `the-well`, `clean-fid`, `pre-commit`, `nodeenv`, `detect-secrets`, `ruff`, etc.) plus `fsspec` (`2024.10.0` vs `2025.3.0`) and `packaging` (`26.4` vs `25.0`) drift. Even the 147-pkg shared venv includes unused runtime packages (`wandb`, `cwevals`, `dill`, `datasets`, `aiohttp`) inherited from `nvSubquadratic`.
   - **Recommendation**: Reconcile `foureyes` to the canonical 147-pkg lockfile at the next maintenance window, isolate Jupyter/dev tools in a separate dev venv, and consider a minimal `distill_vos`-only venv built from `requirements-direct.txt` for future deployments.
5. **[P2-2] Missing offline/isolation env vars in `orchestrator/env_distill.py`**
   - `env_distill.py` exported `HF_HUB_OFFLINE=1` but omitted `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `WANDB_DISABLED=true`, and `PYTHONNOUSERSITE=1` (important given `~/.local` pollution on `ripper` and `work`). Also note `HF_TOKEN` is present in interactive shell environments and should not be forwarded into offline training jobs.
   - **Fix (staged in `wave22_supply_chain.patch`)**: Added `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `WANDB_DISABLED=true`, and `PYTHONNOUSERSITE=1` to `build_distill_env()`.
6. **[P2-3] Implicit `np.load(idx_path)` pickle default in `src/data/tar_vos_reader.py:44`**
   - Relied on NumPy 2.x default `allow_pickle=False`.
   - **Fix (staged in `wave22_supply_chain.patch`)**: Made `np.load(idx_path, allow_pickle=False)` explicit.

#### P3 — Low / Operational Hygiene
7. **[P3-1]** `sam2.1_hiera_large.pt` (898 MB pickle weights) sits unused in the HF cache alongside `model.safetensors`; now strictly bypassed via `use_safetensors=True`.
8. **[P3-2]** `acorn` and `cashew` run Python `3.12.15` (uv-provisioned) vs `3.12.3` (Ubuntu 24.04 system Python) on `foureyes`/`ripper`/`loki`/`work`. Tracked in parity matrix; keep within 3.12.x ABI.
9. **[P3-3]** `src/data/build_autolabel_manifests.py:776,783` extracts trusted private Git-LFS tarballs using system `tar -xf`; keep `verify_sha256=True` enabled when unpacking any newly fetched `autolabel_video` release.

---

## 6. Staged Deliverables & Application Instructions

All artifacts live under `/home/catid/distill_vos_env/supply_chain/`:

| File | Purpose |
|---|---|
| `SUPPLY_CHAIN_AUDIT.md` | This audit report, parity matrix, and P0–P3 findings. |
| `sbom_multidim_venv.json` | Complete 229-package SBOM with RECORD integrity stats, reverse deps, `.pth`, and `.so` inventory. |
| `cluster_parity_6host.json` | Raw 6-host SSH parity snapshot (`foureyes`, `ripper`, `loki`, `work`, `acorn`, `cashew`). |
| `requirements-lock.txt` | Canonical 147-package cluster runtime lockfile (`==`, RECORD SHA-256, local wheel SHA-256, 40-char VCS pin). |
| `requirements-lock-foureyes-extras.txt` | Separate inventory of the 82 `foureyes`-only dev/notebook packages. |
| `requirements-direct.txt` | Minimal 28 direct core packages (100% identical across all 6 hosts). |
| `requirements-local-wheels-hashed.txt` | Directly pip `--require-hashes` consumable lockfile for local `apex`, `causal-conv1d`, `mamba-ssm` wheels. |
| `hf_models_lock.json` | Immutable 40-char commit SHA & file-level SHA-256 lock for SAM 2.1 and DINOv2 teachers. |
| `pth_allowlist.json` | Audited SHA-256 allowlist for the 4 `.pth` startup hooks, local wheels, and `nvSubquadratic` git HEAD. |
| `scripts/build_wheelhouse_lock.sh` | Offline wheelhouse builder (`--download`, `--verify`, `--install-cmd`) targeting `/home/catid/distill_vos_env/wheelhouse/`. |
| `staged/wave22_supply_chain.patch` | Rebased 19-file hardening patch (`sha256: 732661d718a1...`) applying cleanly with **0 fuzz / 0 offset / 0 rejects** on top of the 5-patch Wave-22 stack (`arch dbb2e0da9518` + `stability 2bd4de026d56` + `aug 88f318eec093` + `distill 8f618e2e7a1a` + `leak_guard 06538c7e7bb2`), covering `src/security.py`, teachers, `train_distill.py`, `model_soup.py`, `ensemble_eval.py`, `bench_train_opt.py`, `tar_vos_reader.py`, `env_distill.py`, `launch_distill.py`, `base_distill.yaml`, `test_wave16..21_distill.py`, `tests/test_zero_data_leakage.py`, and `tests/test_supply_chain_hygiene.py`. |
| `staged/tests/test_supply_chain_hygiene.py` | Fast (~6 s) CPU-only automated guard test (13 assertions). |

### How to Apply & Verify (During Next Wave Integration Window)
```bash
# 1. Dry-run verify patch against /home/catid/distill_vos:
patch --dry-run -p1 -d /home/catid/distill_vos < /home/catid/distill_vos_env/supply_chain/staged/wave22_supply_chain.patch

# 2. Apply patch and sync code across all 6 hosts:
patch -p1 -d /home/catid/distill_vos < /home/catid/distill_vos_env/supply_chain/staged/wave22_supply_chain.patch
/home/catid/multidim_env/venv/bin/python /home/catid/distill_vos/orchestrator/launch_distill.py sync-code

# 3. Run CPU-only supply-chain & orchestrator regression tests:
CUDA_VISIBLE_DEVICES="" TMPDIR=/home/catid/distill_vos_env/tmp \
  /home/catid/multidim_env/venv/bin/pytest -v \
  /home/catid/distill_vos/tests/test_supply_chain_hygiene.py \
  /home/catid/distill_vos/orchestrator/test_orchestrator.py
```
