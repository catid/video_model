# Supply-Chain & Dependency Hardening Audit (`second-opt` / `walnut` 8× B300)

**Audit Date:** 2026-11-30  
**Scope:** Live Python 3.13.15 / CUDA 13 / PyTorch 2.15.0 `.venv`, `pyproject.toml`, `uv.lock`, `.pth`/startup hooks, `.dist-info/RECORD` SHA256 integrity, `.git/hooks` (root + nested repos), codebase (`src/`, `scripts/`, `tests/`, `results_vos/`), and host runtime environment.  
**Execution Mode:** Strictly **CPU-only** (`CUDA_VISIBLE_DEVICES=""`), **read-only** on `.venv/`, `src/`, `scripts/`, `tests/`, `data/`, `pyproject.toml`, `uv.lock`, and `external/`. Zero live packages or active GPU runs were disturbed.

---

## 1. Executive Summary & Integrity Verdict

### Live Tampering & Compromise Verdict: **CLEAN (`0 CRITICAL` integrity findings)**

| Integrity Gate | Scope Audited | Result |
|---|---|---|
| `.dist-info/RECORD` SHA256 checksums | 64 distributions, 25,407 rows, **25,343** hashed files | **PASS — 0 mismatches, 0 missing, 0 unhashed code files** |
| Startup hooks (`.pth`, `sitecustomize.py`, `usercustomize.py`) | `.venv` site-packages + base `cpython-3.13.15` stdlib | **PASS — only 2 allowlisted `.pth` files, 0 custom hooks** |
| Untracked / dropped files in `.venv` | `site-packages/` + `.venv/bin/` | **PASS — 0 untracked non-`.pyc` files, 0 orphan `.pyc`, 0 rogue binaries** |
| Git hooks across all nested repos | 7 `.git` directories (root, `external/`, `data/`, `.cache/`) | **PASS — 0 custom hooks (8 active hooks are exact standard `git-lfs` stubs)** |
| `uv.lock` registry & hash coverage | 60 locked packages, **780** wheel + sdist entries | **PASS — 100% SHA256 coverage, 100% `https://pypi.org/simple` (plus editable `.`)** |
| Typosquatting & provenance audit | All 64 installed `.venv` distributions | **PASS — all 64 verified official PyPI (incl. `httpx2`/`httpcore2` + 6 drift pkgs)** |
| Runtime training/eval network isolation | `src/second_opt/{train,eval_downstream,vos/train_vos}.py` | **PASS — 0 runtime network calls during training or eval** |

### Hardening & Policy Posture: **NEEDS POST-FREEZE HARDENING (`26 HIGH`, `5 MEDIUM`, `7 LOW`)**

While **no active compromise or tampering exists**, the repository has significant supply-chain hardening gaps that should be closed immediately after the Gen 10B freeze window:

1. **Zero release cooldown (`exclude-newer`) + unpinned `pyproject.toml`:** 6 of 7 declared dependencies are unpinned, `[tool.uv]` has zero configuration, and **6 locked packages were empirically installed < 7 days after their PyPI upload** (including `packaging==26.4` at **14 hours** and `filelock==4.3.2` at **23.6 hours**).
2. **6 unlocked `.venv` drift packages absent from `uv.lock`:** `av==19.0.2`, `opencv-python-headless==5.0.0.93`, `pyarrow==26.0.1`, `pycocotools==2.0.11`, `tokenizers==0.23.3`, and `torchvision==0.29.2` were installed ad-hoc outside `pyproject.toml`/`uv.lock` (5 are actively imported in `src/`/`scripts/`; `torchvision` is unused).
3. **9 unsafe `torch.load(..., weights_only=False)` sites + 1 raw `pickle.load`:** Every single existing 3.2 GB checkpoint in `results_vos/` AND hybrid optimizer fork blobs (`model.pt`, `rank0.pt`) were **empirically verified to load cleanly with `weights_only=True`**.
4. **Unpinned remote code & dataset fetches:** `scripts/sync_vos_dataset.py` executes `restore.py` straight off `git checkout -f FETCH_HEAD` without commit-SHA pinning; `scripts/download_data.py` and `scripts/download_evals.py` call `hf_hub_download(...)` without pinned 40-character `revision` SHAs or SHA256 digest checks.
5. **Host `LD_LIBRARY_PATH` CWD-hijack footgun + missing offline env guards:** `/etc/profile.d/cuda.sh:2` produces a trailing colon (`LD_LIBRARY_PATH=/usr/local/cuda/lib64:`), which causes glibc `ld.so` to search `.` (CWD) on bare `dlopen("libcudnn.so.9")` fallbacks; training runners also omit `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` / `PYTHONNOUSERSITE=1`.

### Deliverables Produced & Verified

| Deliverable | Path | Verification Status |
|---|---|---|
| Main Audit & Hardening Guide | [`docs/supply_chain_hardening.md`](file:///home/catid/second/docs/supply_chain_hardening.md) | Complete (this document) |
| Hash-Pinned Lock Snapshot | [`requirements-lock.txt`](file:///home/catid/second/requirements-lock.txt) | 59 PyPI pkgs, 780 SHA256 hashes + 6 drift pkgs documented; verified offline via `uv pip install --dry-run --offline --require-hashes --no-deps` (`exit 0`) |
| Offline Supply-Chain Verifier | [`results_vos/verify_supply_chain.py`](file:///home/catid/second/results_vos/verify_supply_chain.py) | Stdlib-only, CPU-only; `--integrity-only` passes live repo (`exit 0`, 25,343 hashes); full mode detects all policy gaps (`exit 1`); 5/5 adversarial tamper fixtures caught (`exit 2`) |

---

## 2. Risk-Ranked Audit Findings

| ID | Severity | Layer | Finding | Exact Location / Evidence | Recommended Fix |
|---|---|---|---|---|---|
| **SC-01** | **HIGH** | L1 (`pyproject.toml` / `uv`) | No `[tool.uv]` release cooldown (`exclude-newer`); **6 packages installed < 7d after PyPI upload** (`packaging` 0.58d, `filelock` 0.98d, `huggingface-hub` 2.29d, `fonttools` 3.23d, `pyyaml` 3.50d, `cuda-pathfinder` 5.30d) | [`pyproject.toml`](file:///home/catid/second/pyproject.toml#L1-L29), [`uv.lock`](file:///home/catid/second/uv.lock) | Add `[tool.uv] exclude-newer = "7 days"` (or `"14 days"`), `no-build = true`, `index-strategy = "first-index"`, explicit `[[tool.uv.index]]`, `[tool.uv.pip] require-hashes = true` (§6.1) |
| **SC-02** | **HIGH** | L1 (`.venv` vs `uv.lock`) | **6 drift packages** in `.venv` are missing from `pyproject.toml` and `uv.lock` (zero lock hashes, broken reproducibility on clean `uv sync`) | `av==19.0.2`, `opencv-python-headless==5.0.0.93`, `pyarrow==26.0.1`, `pycocotools==2.0.11`, `tokenizers==0.23.3`, `torchvision==0.29.2` | Declare & pin the 5 active deps in `pyproject.toml`, drop unused `torchvision` (and unused `scipy`/`einops` if unneeded), re-lock between runs (§6.1) |
| **SC-03** | **HIGH** | L1 (`pyproject.toml`) | 6 of 7 declared runtime/dev dependencies have **no version pin or upper bound**; build dep `setuptools>=68.0` has no upper bound | [`pyproject.toml`](file:///home/catid/second/pyproject.toml#L2-L22) (`numpy`, `scipy`, `huggingface_hub`, `matplotlib`, `einops`, `pytest`, `setuptools>=68.0`) | Exact-pin all direct dependencies and build-system requirement to live verified versions (§6.1) |
| **SC-04** | **HIGH** | L3 (Deserialization) | **9 `torch.load(..., weights_only=False)` calls** enable arbitrary pickle RCE if any shared/tampered `.pt` checkpoint is loaded | [`model_soup.py`](file:///home/catid/second/src/second_opt/vos/model_soup.py#L36), [L112](file:///home/catid/second/src/second_opt/vos/model_soup.py#L112); [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9067), [L9166](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9166), [L9180](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9180); [`eval_gen9b_soup_and_ensemble.py`](file:///home/catid/second/scripts/eval_gen9b_soup_and_ensemble.py#L81); [`eval_v4_ablation.py`](file:///home/catid/second/scripts/eval_v4_ablation.py#L107); [`test_gen10b_train_wiring.py`](file:///home/catid/second/tests/test_gen10b_train_wiring.py#L280-L281) | Switch all 9 sites to `weights_only=True` — empirically verified compatible with all 6 live 3.2 GB checkpoints and hybrid fork blobs (§6.2) |
| **SC-05** | **HIGH** | L3 (Remote Code Exec) | `sync_vos_dataset.py` fetches `datasets` branch via `git checkout -f FETCH_HEAD` and immediately runs `python <repo_dir>/restore.py` without commit-SHA allowlist or integrity check | [`scripts/sync_vos_dataset.py`](file:///home/catid/second/scripts/sync_vos_dataset.py#L204-L295) (`HEAD` currently `3ffe4a5803c7b52e9bd1ee529c10dc386eac3aac`) | Require explicit `--expected-commit` or SHA256 allowlist on `restore.py` / vendor trusted local `restore.py` (§6.4) |
| **SC-06** | **HIGH** | L3 (Unpinned HF Hub) | **3 `hf_hub_download(...)` calls** omit pinned 40-char `revision` commit SHA and do not verify downloaded file SHA256 digests | [`scripts/download_data.py`](file:///home/catid/second/scripts/download_data.py#L102); [`scripts/download_evals.py`](file:///home/catid/second/scripts/download_evals.py#L116), [L158](file:///home/catid/second/scripts/download_evals.py#L158) | Pin all 5 exact 40-char commit SHAs (extracted from local cache) + verify SHA256 hashes (§6.3) |
| **SC-07** | **HIGH** | L3 (Deserialization) | Raw `pickle.load(open(mo, "rb"))` on intermediate overlap-match cache files (also leaks file descriptor) | [`results_vos/audit_data_overlap.py`](file:///home/catid/second/results_vos/audit_data_overlap.py#L786) (previously L499) | Replace `.pkl` cache format with `json` or `np.savez` + `np.load(..., allow_pickle=False)` (§6.6) |
| **SC-08** | **MEDIUM** | L2 / Host Env | `/etc/profile.d/cuda.sh:2` sets `LD_LIBRARY_PATH=/usr/local/cuda/lib64:` (trailing colon = CWD `.`), enabling shared-library hijacking when `attention_3d.py` falls back to bare `ctypes.CDLL("libcudnn.so.9")` | `/etc/profile.d/cuda.sh:2`; [`src/second_opt/vos/attention_3d.py`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1769-L1774) | Fix `/etc/profile.d/cuda.sh` (`${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`), sanitize `LD_LIBRARY_PATH` in runners, and refuse relative `dlopen` fallback in `attention_3d.py` (§6.5, §6.7) |
| **SC-09** | **MEDIUM** | L3 (Offline Isolation) | Study/benchmark runners do not enforce `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `PYTHONNOUSERSITE=1`, `UV_OFFLINE=1` | [`scripts/run_benchmarks.py`](file:///home/catid/second/scripts/run_benchmarks.py#L989-L990); [`scripts/run_d4096_study.py`](file:///home/catid/second/scripts/run_d4096_study.py#L588-L589); [`scripts/run_vos_study.py`](file:///home/catid/second/scripts/run_vos_study.py#L1671-L1677) | Set offline & isolation env defaults in all training/eval subprocess launchers (§6.5) |
| **SC-10** | **MEDIUM** | L3 (`sys.path` / JIT) | Unversioned `sys.path.insert(0, ...)` into `.cache/croissattn_repo` and `external/autolabel_video/hnet_video`; JIT C++ extension build dir created with default umask (`0o775` instead of `0o700`) | [`tests/test_croissattn_nvfp4_stability.py`](file:///home/catid/second/tests/test_croissattn_nvfp4_stability.py#L83); [`tests/test_croissattn_gluon_stability.py`](file:///home/catid/second/tests/test_croissattn_gluon_stability.py#L194); [`scripts/build_vos_cache.py`](file:///home/catid/second/scripts/build_vos_cache.py#L52); [`src/second_opt/vos/ema_clip.py`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1942-L1950) | Pin commit SHAs for `external/` repos; create `~/.cache/second_opt/cpp_ext` with `mode=0o700` (§6.7) |
| **SC-11** | **LOW** | L3 (`np.load`) | 6+ `np.load(...)` calls omit explicit `allow_pickle=False` (relying on NumPy default) | [`build_v10_t16_longsav.py`](file:///home/catid/second/scripts/build_v10_t16_longsav.py#L641), [`build_v9_mevis_lvis_longsav.py`](file:///home/catid/second/scripts/build_v9_mevis_lvis_longsav.py#L1866), [`build_vos_cache.py`](file:///home/catid/second/scripts/build_vos_cache.py#L787), [L813](file:///home/catid/second/scripts/build_vos_cache.py#L813), [`audit_data_overlap.py`](file:///home/catid/second/results_vos/audit_data_overlap.py#L359) | Pass `allow_pickle=False` explicitly on every `np.load(...)` call (§6.6) |

---

## 3. Layer 1 Audit: `.venv` & `uv.lock` Inventory, Drift & Cooldown Analysis

### 3.1 Environment Metadata

- **Interpreter:** CPython `3.13.15` (`/home/catid/.local/share/uv/python/cpython-3.13-linux-x86_64-gnu/bin/python3.13`)
- **Package Manager:** `uv 0.13.5` (`include-system-site-packages = false` in `.venv/pyvenv.cfg`)
- **Lockfile:** [`uv.lock`](file:///home/catid/second/uv.lock) (`version = 1`, `revision = 5`, `requires-python = ">=3.12"`, 60 packages: 59 `https://pypi.org/simple` + 1 `{ editable = "." }`)
- **Hash completeness in `uv.lock`:** **780 / 780** wheel and sdist artifacts carry valid `sha256:<64-hex>` hashes (**0 missing**) and `upload-time` metadata (**0 missing**).

### 3.2 `.venv` vs `uv.lock` vs `pyproject.toml` Drift Summary

- **Installed in `.venv`:** **64** distributions (all `INSTALLER=uv`, all have `RECORD`, 0 `.egg-info`/`.egg-link`).
- **Exact version mismatches between `.venv` and `uv.lock`:** **0**.
- **In `uv.lock` but NOT in `.venv` (expected platform-conditional):** **2**
  - `colorama==0.4.6` (`sys_platform == 'win32'`)
  - `httpx2-jsfetch==1.0` (`sys_platform == 'emscripten'`)
- **In `.venv` but NOT in `uv.lock` (DRIFT — 6 packages, NO lock hashes):**

| Package | Installed Version | Install Timestamp | Cached PyPI Provenance (`~/.cache/uv`) | Codebase Usage (`src/` / `scripts/` / `tests/`) | Post-Freeze Action |
|---|---|---|---|---|---|
| `av` | `19.0.2` | 2026-11-26 14:09:13 | `files.pythonhosted.org/.../av-19.0.2-cp312-abi3-manylinux_2_28_x86_64.whl` | **ACTIVE** (`scripts/build_vos_cache.py`) | Add `av==19.0.2` to `pyproject.toml` & lock |
| `opencv-python-headless` | `5.0.0.93` | 2026-11-26 14:09:13 | `files.pythonhosted.org/.../opencv_python_headless-5.0.0.93-cp37-abi3-manylinux_2_28_x86_64.whl` | **ACTIVE** (`src/second_opt/vos/metrics.py`, 7 scripts, 1 test) | Add `opencv-python-headless==5.0.0.93` to `pyproject.toml` & lock |
| `pyarrow` | `26.0.1` | 2026-11-24 12:45:44 | `files.pythonhosted.org/.../pyarrow-26.0.1-cp313-cp313-manylinux_2_28_x86_64.whl` | **ACTIVE** (`src/second_opt/eval_downstream.py`, `scripts/download_evals.py`, 1 test) | Add `pyarrow==26.0.1` to `pyproject.toml` & lock |
| `pycocotools` | `2.0.11` | 2026-11-26 14:09:13 | `files.pythonhosted.org/.../pycocotools-2.0.11-cp312-abi3-manylinux2014_x86_64...whl` | **ACTIVE** (4 `scripts/build_*.py` + `sync_vos_dataset.py` + 1 test) | Add `pycocotools==2.0.11` to `pyproject.toml` & lock |
| `tokenizers` | `0.23.3` | 2026-11-24 12:45:44 | `files.pythonhosted.org/.../tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64...whl` | **ACTIVE** (`src/second_opt/eval_downstream.py`, `scripts/download_evals.py`) | Add `tokenizers==0.23.3` to `pyproject.toml` & lock |
| `torchvision` | `0.29.2` | 2026-11-26 14:09:13 | `files.pythonhosted.org/.../torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl` | **UNUSED** (0 imports across `src/`, `scripts/`, `tests/`) | Remove from staging venv (or declare explicitly if needed for future evals) |

- **Declared in `pyproject.toml` but UNUSED in `src/`, `scripts/`, `tests/`:**
  - `scipy` (`1.18.1` installed; 0 imports across codebase)
  - `einops` (`0.8.2` installed; 0 imports across codebase)
  *(Both are harmless if kept pinned for compatibility with existing research scripts, or can be removed after freeze to shrink attack surface.)*

- **Direct-URL / Editable / VCS Installs:**
  - Only **1** package has `direct_url.json`: `second-opt==0.1.0` (`{"url": "file:///home/catid/second", "dir_info": {"editable": true}}`). Zero VCS (`git+https://`) or arbitrary URL wheels exist in `.venv`.

- **Typosquatting Verification (`httpx2` / `httpcore2`):**
  - `httpx2==2.16.2` and `httpcore2==2.16.2` were closely inspected because their names resemble `httpx`/`httpcore`. Both are **verified legitimate**: authored by Tom Christie (`https://github.com/pydantic/httpx2`), directly required by `huggingface_hub==2.5.0` (`httpx2<3,>=2.0.0`), present in `uv.lock` from `https://pypi.org/simple`, and pass full `RECORD` SHA256 verification.

### 3.3 Empirical Proof of Zero-Cooldown Exposure (`exclude-newer` Missing)

Comparing each `uv.lock` artifact's PyPI `upload-time` against its `.venv` installation timestamp reveals **6 packages installed inside a 7-day cooldown window** (and **9 inside a 14-day window**):

| Package | Version | PyPI Upload (UTC) | `.venv` Install (UTC) | Age at Install | Cooldown Policy Status |
|---|---|---|---|---|---|
| `packaging` | `26.4` | 2026-11-23 21:44 | 2026-11-24 11:39 | **0.58 days (14.0 h)** | **VIOLATES 7d & 14d** |
| `filelock` | `4.3.2` | 2026-11-27 22:58 | 2026-11-28 22:36 | **0.98 days (23.6 h)** | **VIOLATES 7d & 14d** |
| `huggingface-hub` | `2.5.0` | 2026-11-26 15:42 | 2026-11-28 22:36 | **2.29 days** | **VIOLATES 7d & 14d** |
| `fonttools` | `4.69.1` | 2026-11-25 17:04 | 2026-11-28 22:36 | **3.23 days** | **VIOLATES 7d & 14d** |
| `pyyaml` | `6.0.4` | 2026-11-20 23:37 | 2026-11-24 11:39 | **3.50 days** | **VIOLATES 7d & 14d** |
| `cuda-pathfinder` | `1.9.1` | 2026-11-19 04:26 | 2026-11-24 11:39 | **5.30 days** | **VIOLATES 7d & 14d** |
| `httpx2` | `2.16.2` | 2026-11-16 10:12 | 2026-11-24 11:39 | 8.06 days | Violates 14d (OK @ 7d) |
| `httpcore2` | `2.16.2` | 2026-11-16 10:12 | 2026-11-24 11:39 | 8.06 days | Violates 14d (OK @ 7d) |
| `numpy` | `2.5.5` | 2026-11-15 21:32 | 2026-11-24 11:39 | 8.59 days | Violates 14d (OK @ 7d) |

Compromised PyPI releases (e.g., LiteLLM `.pth` hijack, Ultralytics, `xrpl-py`) are overwhelmingly detected and yanked within **6–72 hours** of upload. Pulling a 14-hour-old `packaging` or 23.6-hour-old `filelock` release puts `walnut` directly inside the blast radius. Configuring `exclude-newer = "7 days"` (or `"14 days"`) in `[tool.uv]` blocks fresh zero-day malicious PyPI uploads automatically.

### 3.4 Complete 64-Package `.venv` Inventory

<details>
<summary>Full inventory of all 64 installed distributions in <code>/home/catid/second/.venv</code> (click to expand)</summary>

| # | Distribution | Version | Installer | In `uv.lock` | `RECORD` | Source / Notes |
|---:|---|---|---|:---:|:---:|---|
| 1 | `anyio` | `4.16.0` | `uv` | Yes | OK | PyPI (`https://pypi.org/simple`) |
| 2 | `av` | `19.0.2` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; active in `build_vos_cache.py`) |
| 3 | `click` | `8.5.1` | `uv` | Yes | OK | PyPI |
| 4 | `contourpy` | `1.4.0` | `uv` | Yes | OK | PyPI |
| 5 | `cuda-bindings` | `13.5.0` | `uv` | Yes | OK | PyPI |
| 6 | `cuda-pathfinder` | `1.9.1` | `uv` | Yes | OK | PyPI |
| 7 | `cuda-toolkit` | `13.2.2` | `uv` | Yes | OK | PyPI |
| 8 | `cycler` | `0.12.1` | `uv` | Yes | OK | PyPI |
| 9 | `einops` | `0.8.2` | `uv` | Yes | OK | PyPI (declared in `pyproject.toml`, 0 imports) |
| 10 | `filelock` | `4.3.2` | `uv` | Yes | OK | PyPI (installed 0.98d after upload) |
| 11 | `fonttools` | `4.69.1` | `uv` | Yes | OK | PyPI |
| 12 | `fsspec` | `2026.9.0` | `uv` | Yes | OK | PyPI |
| 13 | `h11` | `0.16.0` | `uv` | Yes | OK | PyPI |
| 14 | `hf-xet` | `1.8.0` | `uv` | Yes | OK | PyPI |
| 15 | `httpcore2` | `2.16.2` | `uv` | Yes | OK | PyPI (`pydantic/httpx2`) |
| 16 | `httpx2` | `2.16.2` | `uv` | Yes | OK | PyPI (`pydantic/httpx2`, required by `huggingface_hub`) |
| 17 | `huggingface_hub` | `2.5.0` | `uv` | Yes | OK | PyPI (declared unpinned) |
| 18 | `idna` | `3.20` | `uv` | Yes | OK | PyPI |
| 19 | `iniconfig` | `2.3.1` | `uv` | Yes | OK | PyPI |
| 20 | `Jinja2` | `3.1.6` | `uv` | Yes | OK | PyPI |
| 21 | `kiwisolver` | `1.5.1` | `uv` | Yes | OK | PyPI |
| 22 | `MarkupSafe` | `3.0.4` | `uv` | Yes | OK | PyPI |
| 23 | `matplotlib` | `3.11.2` | `uv` | Yes | OK | PyPI (declared unpinned) |
| 24 | `mpmath` | `1.3.0` | `uv` | Yes | OK | PyPI |
| 25 | `networkx` | `3.7` | `uv` | Yes | OK | PyPI |
| 26 | `numpy` | `2.5.5` | `uv` | Yes | OK | PyPI (declared unpinned) |
| 27 | `nvidia-cublas` | `13.4.1.3` | `uv` | Yes | OK | PyPI |
| 28 | `nvidia-cuda-cccl` | `13.3.5.0.6` | `uv` | Yes | OK | PyPI |
| 29 | `nvidia-cuda-cupti` | `13.2.86` | `uv` | Yes | OK | PyPI |
| 30 | `nvidia-cuda-nvrtc` | `13.2.86` | `uv` | Yes | OK | PyPI |
| 31 | `nvidia-cuda-runtime` | `13.2.86` | `uv` | Yes | OK | PyPI |
| 32 | `nvidia-cudnn-cu13` | `9.26.0.51` | `uv` | Yes | OK | PyPI |
| 33 | `nvidia-cufft` | `12.2.0.57` | `uv` | Yes | OK | PyPI |
| 34 | `nvidia-cufile` | `1.17.1.22` | `uv` | Yes | OK | PyPI |
| 35 | `nvidia-cusolver` | `12.2.0.11` | `uv` | Yes | OK | PyPI |
| 36 | `nvidia-cusparse` | `12.7.10.12` | `uv` | Yes | OK | PyPI |
| 37 | `nvidia-cusparselt-cu13` | `0.8.1` | `uv` | Yes | OK | PyPI |
| 38 | `nvidia-nccl-cu13` | `2.30.7` | `uv` | Yes | OK | PyPI |
| 39 | `nvidia-nvjitlink` | `13.5.37` | `uv` | Yes | OK | PyPI |
| 40 | `nvidia-nvshmem-cu13` | `3.7.2` | `uv` | Yes | OK | PyPI |
| 41 | `nvidia-nvtx` | `13.2.86` | `uv` | Yes | OK | PyPI |
| 42 | `opencv-python-headless` | `5.0.0.93` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; active in `vos/metrics.py` + scripts) |
| 43 | `packaging` | `26.4` | `uv` | Yes | OK | PyPI (installed 0.58d after upload) |
| 44 | `pillow` | `13.0.0` | `uv` | Yes | OK | PyPI (imported directly by 2 scripts; transitive via `matplotlib`) |
| 45 | `pluggy` | `1.7.0` | `uv` | Yes | OK | PyPI |
| 46 | `pyarrow` | `26.0.1` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; active in `eval_downstream.py` + `download_evals.py`) |
| 47 | `pycocotools` | `2.0.11` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; active in 4 VOS scripts) |
| 48 | `Pygments` | `2.21.0` | `uv` | Yes | OK | PyPI |
| 49 | `pyparsing` | `3.3.3` | `uv` | Yes | OK | PyPI |
| 50 | `pytest` | `9.2.0` | `uv` | Yes | OK | PyPI (declared unpinned in `[project.optional-dependencies].dev`) |
| 51 | `python-dateutil` | `4.0.0` | `uv` | Yes | OK | PyPI |
| 52 | `PyYAML` | `6.0.4` | `uv` | Yes | OK | PyPI |
| 53 | `scipy` | `1.18.1` | `uv` | Yes | OK | PyPI (declared unpinned; 0 imports) |
| 54 | `second-opt` | `0.1.0` | `uv` | Yes | OK | Editable `file:///home/catid/second` |
| 55 | `setuptools` | `84.2.1` | `uv` | Yes | OK | PyPI (build dep `>=68.0`) |
| 56 | `sympy` | `1.14.0` | `uv` | Yes | OK | PyPI |
| 57 | `tokenizers` | `0.23.3` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; active in `eval_downstream.py` + `download_evals.py`) |
| 58 | `torch` | `2.15.0` | `uv` | Yes | OK | PyPI (only pinned dep in `pyproject.toml`) |
| 59 | `torchvision` | `0.29.2` | `uv` | **NO (DRIFT)** | OK | PyPI (cached wheel; 0 imports across repo) |
| 60 | `tqdm` | `4.70.1` | `uv` | Yes | OK | PyPI |
| 61 | `triton` | `3.9.0` | `uv` | Yes | OK | PyPI (imported directly in 30 `src/` files; transitive via `torch`) |
| 62 | `truststore` | `0.10.5` | `uv` | Yes | OK | PyPI |
| 63 | `typing_extensions` | `4.16.0` | `uv` | Yes | OK | PyPI |
| 64 | `tzdata` | `2026.6` | `uv` | Yes | OK | PyPI |

</details>

---

## 4. Layer 2 Audit: Startup Hooks, `RECORD` Tampering & Git Integrity

### 4.1 `.pth`, `sitecustomize.py`, and `usercustomize.py` Audit (LiteLLM Vector)

Every `.pth` file across `.venv/lib/python3.13/site-packages/` and the base CPython 3.13.15 installation (`/home/catid/.local/share/uv/python/cpython-3.13-linux-x86_64-gnu/lib/python3.13/`) was inspected:

1. `.venv/lib/python3.13/site-packages/__editable__.second_opt-0.1.0.pth` (23 bytes):
   - Content: `/home/catid/second/src` (pure path entry, **zero** executable `import` lines).
   - Verified in `second_opt-0.1.0.dist-info/RECORD`.
2. `.venv/lib/python3.13/site-packages/distutils-precedence.pth` (151 bytes):
   - Content: `import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = os.environ.get(var, 'local') == 'local'; enabled and __import__('_distutils_hack').add_shim(); `
   - Exact upstream `setuptools==84.2.1` hook; SHA256 matches `setuptools-84.2.1.dist-info/RECORD`.
3. `sitecustomize.py` / `usercustomize.py`: **None present** in `.venv` or base CPython 3.13.15.
4. User-site note: `~/.local/lib/python3.14/site-packages/` exists for system Python 3.14 (contains PDF tooling such as `pymupdf`, `onnxruntime`), NOT Python 3.13, and `.venv/pyvenv.cfg` enforces `include-system-site-packages = false`. Setting `PYTHONNOUSERSITE=1` in all training/eval launchers prevents accidental user-site leakage if system Python or a misconfigured venv is ever invoked.

### 4.2 `.dist-info/RECORD` Full SHA256 & Untracked File Verification

- **RECORD rows scanned:** `25,407` across all 64 `.dist-info` directories.
- **Hashed files verified (`.py`, `.so`, `.pth`, metadata, console scripts):** **`25,343 / 25,343` matched SHA256 (`0` mismatches, `0` missing)**.
- **Non-standard unhashed entries:** `0` (only standard `RECORD`, `INSTALLER`, `REQUESTED`, `direct_url.json`, and `.pyc` entries omit hashes).
- **Untracked non-`.pyc` files in `site-packages/`:** `0`.
- **Orphan `.pyc` files (no corresponding `.py`):** `0`.
- **Untracked `.venv/bin/` entries:** Only the 10 standard `uv venv` activate/deactivate/pydoc scripts plus `python`/`python3`/`python3.13` symlinks.

### 4.3 Git Hooks & Nested Repository Remotes

All 7 `.git` directories under `/home/catid/second` were inspected:

| Repository | Remote URL | `HEAD` Commit | Active (non-`.sample`) Hooks | Verdict |
|---|---|---|---|---|
| `.git` (root) | *(none configured)* | *(initial working tree)* | None (`0`) | CLEAN |
| `external/autolabel_video` | `git@github.com:catid/autolabel_video.git` | `b1b396fc144c43b1ea44218d84562f1a2ae46063` | `post-checkout`, `post-commit`, `post-merge`, `pre-push` | Standard `git-lfs` stubs only |
| `external/deltatok` | `https://github.com/amazon-far/deltatok.git` | `8cfafc97beda9649f5660536366a0da86821cfc4` | None (`0`) | CLEAN |
| `data/autolabel_datasets/repo` | `git@github.com:catid/autolabel_video.git` (`datasets`) | `3ffe4a5803c7b52e9bd1ee529c10dc386eac3aac` | `post-checkout`, `post-commit`, `post-merge`, `pre-push` | Standard `git-lfs` stubs only |
| `.cache/croissattn_repo` | `https://github.com/catid/CroissAttn.git` | *(cached ref)* | None (`0`) | CLEAN |
| `.cache/gdn2_repo` | `https://github.com/catid/gdn2.git` | *(cached ref)* | None (`0`) | CLEAN |
| `.cache/video_model_repo` | `git@github.com:catid/video_model.git` | *(cached ref)* | None (`0`) | CLEAN |

### 4.4 Host Dynamic-Linker Footgun (`LD_LIBRARY_PATH` Trailing Colon)

Inspecting the live environment revealed:
```text
LD_LIBRARY_PATH=/usr/local/cuda/lib64:
```
Traced to `/etc/profile.d/cuda.sh:2`:
```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
```
When `LD_LIBRARY_PATH` starts unset, this appends a **trailing colon**, which POSIX/glibc `ld.so` interprets as **`.` (current working directory)**! Any bare `dlopen("libcudnn.so.9")` call (such as the fallback path in [`src/second_opt/vos/attention_3d.py`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1770-L1774)) would load a malicious `./libcudnn.so.9` if invoked from an untrusted directory.

---

## 5. Layer 3 Audit: Codebase Supply-Chain & Deserialization Surface

AST + regex analysis across all **117** `.py` files in `src/`, `scripts/`, `tests/`, and `results_vos/` found:

- **Zero** `trust_remote_code=True`
- **Zero** `torch.hub.load` / `load_state_dict_from_url`
- **Zero** `yaml.load` / `yaml.unsafe_load`
- **Zero** builtin `eval()` / `exec()` calls (all earlier regex hits were comments or `model.eval()`)
- **Zero** `subprocess.*(..., shell=True)` or `os.system()` / `os.popen()`
- **Zero** `tarfile` / `zipfile` `.extract()` / `.extractall()` calls (scripts stream members in-memory only)
- **Zero** runtime `pip install` / `uv pip` / `curl` / `wget` calls in `src/` or `scripts/`
- **Zero** runtime network calls during training or eval (`src/second_opt/train.py`, `src/second_opt/eval_downstream.py`, `src/second_opt/vos/train_vos.py` read exclusively from local `/home/catid/second/data/`).

### Concrete Codebase Risks Requiring Post-Freeze Patches

1. **`torch.load(..., weights_only=False)` (9 call sites — HIGH):**
   - [`src/second_opt/vos/model_soup.py`](file:///home/catid/second/src/second_opt/vos/model_soup.py#L36), [L112](file:///home/catid/second/src/second_opt/vos/model_soup.py#L112)
   - [`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9067), [L9166](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9166), [L9180](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9180)
   - [`scripts/eval_gen9b_soup_and_ensemble.py`](file:///home/catid/second/scripts/eval_gen9b_soup_and_ensemble.py#L81)
   - [`scripts/eval_v4_ablation.py`](file:///home/catid/second/scripts/eval_v4_ablation.py#L107)
   - [`tests/test_gen10b_train_wiring.py`](file:///home/catid/second/tests/test_gen10b_train_wiring.py#L280-L281)
   - **Empirical compatibility test:** All **6** existing 3.2 GB checkpoints under `results_vos/` (`gen9b_full/*`, `gen9b_gate/*`, `gen9b_regate/*`) AND in-memory CPU fork checkpoints (`model.pt` + `rank0.pt` from `build_hyb_norokls_normuon_v3_optimizer`, EMA, ZClip, `VOSModelConfig().to_dict()`) **passed `torch.load(..., weights_only=True)` with zero errors**.
2. **Raw `pickle.load` (1 call site — HIGH):**
   - [`results_vos/audit_data_overlap.py`](file:///home/catid/second/results_vos/audit_data_overlap.py#L786): `d = pickle.load(open(mo, "rb"))` loads intermediate shard-match dicts via pickle and leaks the open file handle. Replace with JSON or `np.savez` (`allow_pickle=False`).
3. **Unpinned `hf_hub_download(...)` (3 call sites — HIGH):**
   - [`scripts/download_data.py`](file:///home/catid/second/scripts/download_data.py#L102): downloads `kjj0/finewebedu10B-gpt2` without `revision=` or SHA256 verification. Local cached revision: **`440d9d739f970c5d80492e12e81d63d60622ca30`**.
   - [`scripts/download_evals.py`](file:///home/catid/second/scripts/download_evals.py#L116), [L158](file:///home/catid/second/scripts/download_evals.py#L158): downloads 4 HuggingFace repos without `revision=` or SHA256 checks. Local cached revisions & file SHA256 digests:
     - `gpt2` (`tokenizer.json`): revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, `sha256:8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`
     - `Salesforce/wikitext` (`wikitext-103-raw-v1/test-00000-of-00001.parquet`): revision `b08601e04326c79dfdd32d625aee71d232d685c3`, `sha256:5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`
     - `EleutherAI/lambada_openai` (`data/lambada_test_en.jsonl`): revision `900124bf3b8235c6daf21033af9948b3f07346c4`, `sha256:4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226`
     - `Rowan/hellaswag` (`data/validation-00000-of-00001.parquet`): revision `218ec52e09a7e7462a5400043bb9a69a41d06b76`, `sha256:899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd`
4. **Unpinned remote script execution in `scripts/sync_vos_dataset.py` (HIGH):**
   - [`scripts/sync_vos_dataset.py`](file:///home/catid/second/scripts/sync_vos_dataset.py#L204-L295) runs `git fetch origin datasets && git checkout -f FETCH_HEAD`, then executes `subprocess.run([sys.executable, str(repo_dir / "restore.py"), ...])`. If the remote `datasets` branch is ever force-pushed or compromised, arbitrary Python executes immediately on `walnut`. Pin `--expected-commit` or verify `restore.py` SHA256 against an allowlist before execution.
5. **Implicit `np.load(...)` (LOW), `ctypes.CDLL` fallback & JIT cache permissions (MEDIUM):**
   - 6+ `np.load(...)` calls omit explicit `allow_pickle=False`.
   - [`src/second_opt/vos/attention_3d.py`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1769-L1774) falls back to bare `"libcudnn.so.9"` / `"libcudnn_graph.so.9"` when `_find_cudnn_lib_dir()` returns `None` (amplified by trailing `:` in `LD_LIBRARY_PATH`).
   - [`src/second_opt/vos/ema_clip.py`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1942-L1950) JIT-compiles `csrc/ddp_bf16_zclip_hook.cu` into `~/.cache/second_opt/cpp_ext/` (good: SHA256-keyed + `fcntl.flock`, but should create directories with `mode=0o700`).
   - Note on `external/` (read-only reference repos): `external/deltatok/{models/deltatok.py:128,training/base.py:322,349}` and `.cache/gdn2_repo/pretrain.py:176` contain legacy unhardened `torch.load(...)` / `from_pretrained(...)` calls, but **none of those files are imported by `src/` or `scripts/`**. Keep them strictly isolated (never add `external/deltatok` or `.cache/gdn2_repo` to `sys.path`).

---

## 6. Ready-to-Apply Hardening Patches (Apply Between Runs After Gen 10B Freeze)

> **IMPORTANT:** Do **NOT** apply these patches or run `uv lock` / `uv sync` while the 8× B300 Gen 10B training run is active. Apply cleanly during a maintenance window between runs, verify in a staging venv first, then run `results_vos/verify_supply_chain.py`.

### 6.1 Hardened `pyproject.toml` Patch (Schema-Validated Against `uv 0.13.5`)

*Note on `uv 0.13.5` schema:* `locked = true` and `frozen = true` are **CLI/environment controls** (`--frozen`, `--locked`, `UV_FROZEN=1`, `UV_LOCKED=1`) rather than `[tool.uv]` TOML fields (tested directly against `uv 0.13.5`). Meanwhile, `exclude-newer`, `index-strategy`, `no-build`, `no-build-isolation`, `python-downloads`, `[[tool.uv.index]]`, and `[tool.uv.pip]` (`require-hashes = true`, `verify-hashes = true`) are all natively validated TOML settings.

```diff
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,29 +1,66 @@
 [build-system]
-requires = ["setuptools>=68.0"]
+requires = ["setuptools==84.2.1"]
 build-backend = "setuptools.build_meta"
 
 [project]
 name = "second-opt"
 version = "0.1.0"
 description = "Accelerated second-order matrix optimizers (Shampoo, OKLS, and more) with 8-GPU LLM training benchmarks"
-requires-python = ">=3.12"
+requires-python = ">=3.12,<3.14"
 dependencies = [
     "torch==2.15.0",
-    "numpy",
-    "scipy",
-    "huggingface_hub",
-    "matplotlib",
-    "einops",
+    "numpy==2.5.5",
+    "scipy==1.18.1",
+    "huggingface-hub==2.5.0",
+    "matplotlib==3.11.2",
+    "pillow==13.0.0",
+    "einops==0.8.2",
+    # Previously unlocked .venv drift packages actively imported by src/ & scripts/:
+    "av==19.0.2",
+    "opencv-python-headless==5.0.0.93",
+    "pyarrow==26.0.1",
+    "pycocotools==2.0.11",
+    "tokenizers==0.23.3",
 ]
 
 [project.optional-dependencies]
 dev = [
-    "pytest",
+    "pytest==9.2.0",
 ]
 
 [tool.setuptools.packages.find]
 where = ["src"]
 
 [tool.pytest.ini_options]
 testpaths = ["tests"]
 addopts = "-v"
+
+[tool.uv]
+required-version = ">=0.13.5"
+# Block PyPI artifacts uploaded less than 7 days ago (raise to "14 days" once stable)
+exclude-newer = "7 days"
+# Prevent dependency confusion across indexes
+index-strategy = "first-index"
+# Disallow building third-party sdists (prevents setup.py / PEP 517 build-hook RCE; local editable still builds)
+no-build = true
+no-build-isolation = true
+python-downloads = "never"
+managed = true
+link-mode = "hardlink"
+
+[[tool.uv.index]]
+name = "pypi"
+url = "https://pypi.org/simple"
+default = true
+
+[tool.uv.pip]
+require-hashes = true
+verify-hashes = true
+generate-hashes = true
+no-build = true
+no-build-isolation = true
+index-strategy = "first-index"
+exclude-newer = "7 days"
```

**Post-freeze re-lock & verification workflow (zero mutation of live `.venv` until staging passes):**
```bash
# 1. Re-lock with cooldown + explicit index (wait until all pinned packages are >= 7d old, or use --exclude-newer-package for audited pins):
CUDA_VISIBLE_DEVICES="" uv lock --no-upgrade

# 2. Check for known CVEs & PyPI quarantine/yank advisories:
CUDA_VISIBLE_DEVICES="" uv audit

# 3. Export fresh hash-pinned requirements-lock.txt:
CUDA_VISIBLE_DEVICES="" uv export --frozen --no-emit-project --all-extras --format requirements.txt -o requirements-lock.txt

# 4. Dry-run into a fresh staging venv (NEVER overwrite live .venv directly):
CUDA_VISIBLE_DEVICES="" UV_FROZEN=1 uv sync --frozen --no-build-isolation --extra dev --active # inside staging venv

# 5. Run full offline supply-chain verifier (must exit 0 once all patches below land):
CUDA_VISIBLE_DEVICES="" .venv/bin/python results_vos/verify_supply_chain.py
```

### 6.2 Safe Checkpoint Loading (`weights_only=True` Across All 9 Sites)

```diff
--- a/src/second_opt/vos/model_soup.py
+++ b/src/second_opt/vos/model_soup.py
@@ -33,7 +33,7 @@
     if which not in STATE_DICT_KEYS:
         raise ValueError(f"which must be one of {sorted(STATE_DICT_KEYS)}, got {which!r}")
     if not isinstance(ckpt, Mapping):
-        ckpt = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
+        ckpt = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
     key = STATE_DICT_KEYS[which]
@@ -109,7 +109,7 @@
     sds: list[dict[str, torch.Tensor]] = []
     meta: dict[str, Any] = {}
     for i, p in enumerate(paths):
-        ck = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
+        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
         if i == 0:
             meta = {k: ck[k] for k in ("model_preset", "model_config") if k in ck}

--- a/src/second_opt/vos/train_vos.py
+++ b/src/second_opt/vos/train_vos.py
@@ -9064,7 +9064,7 @@
         eval_only_ckpt = str(getattr(args, "eval_only_checkpoint", "") or "").strip()
         if eval_only_ckpt:
             ckpt_p = Path(eval_only_ckpt).expanduser()
-            ckpt_obj = torch.load(ckpt_p, map_location="cpu", weights_only=False)
+            ckpt_obj = torch.load(ckpt_p, map_location="cpu", weights_only=True, mmap=True)
             sd_load = ckpt_obj.get("ema_state_dict") or ckpt_obj.get("model_state_dict") or ckpt_obj
@@ -9163,7 +9163,7 @@
         resume_fork_path = str(getattr(args, "resume_from_fork", "") or "").strip()
         if resume_fork_path and total_steps > 0:
             fork_dir_r = _resolve_fork_dir(resume_fork_path)
-            model_blob = torch.load(fork_dir_r / "model.pt", map_location="cpu", weights_only=False)
+            model_blob = torch.load(fork_dir_r / "model.pt", map_location="cpu", weights_only=True, mmap=True)
             resume_fork_meta = dict(model_blob["meta"])
@@ -9177,8 +9177,8 @@
             unwrap_vos_model(raw_model).load_state_dict(model_blob["model_state_dict"], strict=True)
             del model_blob
             rank_blob = torch.load(
-                fork_dir_r / f"rank{int(ctx.rank)}.pt", map_location=ctx.device, weights_only=False
+                fork_dir_r / f"rank{int(ctx.rank)}.pt", map_location=ctx.device, weights_only=True
             )

--- a/scripts/eval_gen9b_soup_and_ensemble.py
+++ b/scripts/eval_gen9b_soup_and_ensemble.py
@@ -78,7 +78,7 @@
 def _build_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
-    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
+    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
     preset = str(ckpt["model_preset"])

--- a/scripts/eval_v4_ablation.py
+++ b/scripts/eval_v4_ablation.py
@@ -104,7 +104,7 @@
 def _build_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
-    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
+    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
     mcfg = dict(ckpt.get("model_config") or {})

--- a/tests/test_gen10b_train_wiring.py
+++ b/tests/test_gen10b_train_wiring.py
@@ -277,8 +277,8 @@
     assert meta["fork_step"] == 11 and meta["fork_total_steps"] == 20
     assert meta["pinned_stage_ends"] is None or meta["pinned_stage_ends"][-1] == 20
-    blob_m = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=False)
-    blob_r = torch.load(fork_dir / "rank0.pt", map_location="cpu", weights_only=False)
+    blob_m = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=True)
+    blob_r = torch.load(fork_dir / "rank0.pt", map_location="cpu", weights_only=True)
```

### 6.3 Pinning HuggingFace Hub Revisions & SHA256 Digests (`scripts/download_*.py`)

```diff
--- a/scripts/download_data.py
+++ b/scripts/download_data.py
@@ -23,6 +23,7 @@
 from huggingface_hub import hf_hub_download
 
 REPO_ID = "kjj0/finewebedu10B-gpt2"
+REPO_REVISION = "440d9d739f970c5d80492e12e81d63d60622ca30"
 HEADER_BYTES = 1024
@@ -102,6 +103,7 @@
     hf_hub_download(
         repo_id=repo_id,
         filename=filename,
         repo_type="dataset",
+        revision=REPO_REVISION,
         local_dir=str(output_dir),
         force_download=force_download,
     )

--- a/scripts/download_evals.py
+++ b/scripts/download_evals.py
@@ -23,29 +23,37 @@
 from tokenizers import Tokenizer
 
 DEFAULT_EVAL_DIR = Path("/home/catid/second/data/evals")
+GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
+GPT2_TOKENIZER_SHA256 = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
 
 EVAL_ASSETS = [
     {
         "name": "wikitext103_test",
         "repo_id": "Salesforce/wikitext",
+        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
         "repo_type": "dataset",
         "filename": "wikitext-103-raw-v1/test-00000-of-00001.parquet",
         "dest_name": "wikitext103_test.parquet",
+        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
     },
     {
         "name": "lambada_openai",
         "repo_id": "EleutherAI/lambada_openai",
+        "revision": "900124bf3b8235c6daf21033af9948b3f07346c4",
         "repo_type": "dataset",
         "filename": "data/lambada_test_en.jsonl",
         "dest_name": "lambada_test_en.jsonl",
+        "sha256": "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
     },
     {
         "name": "hellaswag_val",
         "repo_id": "Rowan/hellaswag",
+        "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
         "repo_type": "dataset",
         "filename": "data/validation-00000-of-00001.parquet",
         "dest_name": "hellaswag_val.parquet",
+        "sha256": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
     },
 ]
```
*(Pass `revision=GPT2_REVISION` at L116 and `revision=asset["revision"]` at L158, and verify `hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha256` inside `_verify_asset` and `_ensure_gpt2_tokenizer`.)*

### 6.4 Hardening Remote `restore.py` Execution in `scripts/sync_vos_dataset.py`

Before executing `repo_dir / "restore.py"` at [`scripts/sync_vos_dataset.py`](file:///home/catid/second/scripts/sync_vos_dataset.py#L281-L293), verify the SHA256 digest of `restore.py` (and its imported siblings `release_annotations.py`, `release_media.py`) against a locally checked-in allowlist (or require an explicit `--expected-commit <40-hex-sha>` checked against `git -C repo_dir rev-parse HEAD`) so a compromised remote branch cannot silently achieve RCE on `walnut`:

```python
# In scripts/sync_vos_dataset.py before executing restore.py:
ALLOWED_RESTORE_SHA256 = {
    # Populate with sha256sum of audited restore.py / release_*.py before updating:
    "restore.py": "<verified-sha256>",
    "release_annotations.py": "<verified-sha256>",
    "release_media.py": "<verified-sha256>",
}
for fname, expected in ALLOWED_RESTORE_SHA256.items():
    fpath = repo_dir / fname
    actual = compute_file_sha256(fpath)
    if actual != expected:
        raise RuntimeError(
            f"Refusing to execute unverified {fname} from {remote_url}: "
            f"got sha256:{actual}, expected sha256:{expected}. Audit diff before updating allowlist."
        )
```

### 6.5 Offline & Subprocess Isolation Enforcement in Training Runners

Add this helper to `scripts/run_benchmarks.py`, `scripts/run_d4096_study.py`, and `scripts/run_vos_study.py` wherever `env = os.environ.copy()` is constructed:

```python
# Enforce air-gapped runtime execution & strip CWD-hijack empty segments from LD_LIBRARY_PATH
env["HF_HUB_OFFLINE"] = "1"
env["TRANSFORMERS_OFFLINE"] = "1"
env["HF_HUB_DISABLE_TELEMETRY"] = "1"
env["PYTHONNOUSERSITE"] = "1"
env["UV_OFFLINE"] = "1"
if env.get("LD_LIBRARY_PATH"):
    clean_ld = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if p and p.startswith("/"))
    if clean_ld:
        env["LD_LIBRARY_PATH"] = clean_ld
    else:
        env.pop("LD_LIBRARY_PATH", None)
```

### 6.6 Explicit `allow_pickle=False` & Removing `pickle.load`

1. In [`scripts/build_v10_t16_longsav.py`](file:///home/catid/second/scripts/build_v10_t16_longsav.py#L641), [`scripts/build_v9_mevis_lvis_longsav.py`](file:///home/catid/second/scripts/build_v9_mevis_lvis_longsav.py#L1866), and [`scripts/build_vos_cache.py`](file:///home/catid/second/scripts/build_vos_cache.py#L787), [L813](file:///home/catid/second/scripts/build_vos_cache.py#L813), pass `allow_pickle=False` explicitly: `np.load(ipath, allow_pickle=False)`.
2. In [`results_vos/audit_data_overlap.py`](file:///home/catid/second/results_vos/audit_data_overlap.py#L786) (and its matching `pickle.dump` writer), replace `.pkl` intermediate match files with `.json` (`json.loads(mo.read_text())`) so zero pickle deserialization exists anywhere in the repo.

### 6.7 `ctypes.CDLL` Absolute-Path Guard & JIT Cache Permissions

1. In [`src/second_opt/vos/attention_3d.py`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1769-L1774), refuse the relative `"libcudnn.so.9"` fallback if `lib_dir` is `None` (only load from the verified `.venv` `nvidia.cudnn` absolute path or an explicit absolute system path `/usr/local/cuda/lib64/libcudnn.so.9`).
2. In [`src/second_opt/vos/ema_clip.py`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1949), create the JIT extension directory with owner-only permissions: `build_dir.mkdir(mode=0o700, parents=True, exist_ok=True)`.

---

## 7. Reusable Offline Integrity Verifier (`results_vos/verify_supply_chain.py`)

[`results_vos/verify_supply_chain.py`](file:///home/catid/second/results_vos/verify_supply_chain.py) is a zero-dependency (Python 3.12+ stdlib-only), CPU-only, strictly offline verifier with two primary modes:

### Pre-Flight Gate (Usable Immediately During Gen 10B Freeze)
```bash
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python results_vos/verify_supply_chain.py --integrity-only
```
- Verifies **all 25,343** `.dist-info/RECORD` SHA256 checksums (~14s), `.pth` allowlist, zero `sitecustomize`/`usercustomize`, zero untracked `site-packages` or `.venv/bin` files, all 7 `.git/hooks` directories, 100% `uv.lock` SHA256 coverage, and `requirements-lock.txt` parity.
- **Current live result:** `PASS (exit 0)` (`CRITICAL=0 HIGH=0 MEDIUM=0 LOW=0`).

### Full CI / Post-Freeze Policy Audit
```bash
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python results_vos/verify_supply_chain.py
```
- Runs all integrity gates PLUS `.venv` vs `uv.lock` drift & typosquat checks, `pyproject.toml` pin/`[tool.uv]` policy checks, full AST static scan (`torch.load`, `pickle`, `np.load`, `yaml.load`, `eval`/`exec`, `trust_remote_code`, `torch.hub`, unpinned `hf_hub_download`, `shell=True`, archive extraction, runtime installs), and `LD_LIBRARY_PATH`/`PYTHONPATH` hygiene checks.
- **Exit codes:** `0` = all checks pass, `1` = policy/hardening violation, `2` = **CRITICAL** integrity/tampering/rogue-hook violation.
- **Current live result:** `FAIL - HARDENING/POLICY VIOLATION (exit 1)` (`CRITICAL=0 HIGH=26 MEDIUM=5 LOW=7`).

---

## 8. Operational Rules for Safe Package Management on `walnut`

1. **NEVER mutate `/home/catid/second/.venv` during active GPU runs** and **NEVER run ad-hoc `uv pip install <pkg>`** into `.venv`. Every package MUST be declared in `pyproject.toml`, locked into `uv.lock` with SHA256 hashes, and synced via `UV_FROZEN=1 uv sync --frozen --no-build-isolation`.
2. **Enforce a >= 7-day (recommended 14-day) PyPI release cooldown:** Always keep `exclude-newer = "7 days"` in `[tool.uv]` so zero-day compromised PyPI releases cannot resolve. Never pass `--exclude-newer false` except for an urgent CVE patch verified directly against the upstream signed release tag.
3. **Verify before adding any new dependency:**
   - Check exact spelling on PyPI and verify source repository URL + maintainer + release age >= 7 days.
   - Prefer pre-built wheels (`no-build = true`); never execute untrusted third-party `setup.py` / PEP 517 build hooks.
   - Run `uv audit` to check CVE databases and PyPI quarantine/yank status.
4. **Protect the Blackwell B300 CUDA/PyTorch stack:** Pin exact versions of `torch==2.15.0`, `triton==3.9.0`, and all `nvidia-*` / `cuda-*` wheels in `uv.lock` + `requirements-lock.txt`. Test any stack upgrade in a separate staging venv (`.venv-staging`) first, run `verify_supply_chain.py --venv .venv-staging`, and run the GPU smoke suite before swapping.
5. **Fix the host `/etc/profile.d/cuda.sh` trailing colon:** Update line 2 from:
   ```sh
   export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
   ```
   to:
   ```sh
   export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   ```
6. **Run pre-flight integrity verification before major multi-GPU launches:**
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python results_vos/verify_supply_chain.py --integrity-only
   ```
   Once the post-freeze patches in §6 are applied, switch CI and pre-flight scripts to full strict mode (without `--integrity-only`) so any regression (`weights_only=False`, drift package, unpinned HF download, rogue `.pth` hook, or `RECORD` tamper) fails fast before burning 8× B300 GPU hours.
