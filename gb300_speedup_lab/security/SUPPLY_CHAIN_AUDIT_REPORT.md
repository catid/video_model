# Python & ML Supply-Chain Security Audit Report (`gb300_speedup_lab` / `gb300_frontier_archs`)

- **Audit Date (UTC):** 2026-11-30
- **Auditor:** `supply-chain-hardener` (100% CPU-only, read-only against live environments & upstream trees)
- **Hosts Audited:**
  - `gemini1` (`aarch64`, `Python 3.13.15`, `uv 0.13.5`, `torch 2.15.0+cu132`, `triton 3.9.0`)
  - `gemini2` (`aarch64`, `Python 3.13.15`, `uv 0.13.5`, `torch 2.15.0+cu132`, `triton 3.9.0` — read-only SSH audit, zero host mutations)
- **Scope:**
  - Active Python environments on `gemini1`: `/home/catid/exp4k_stage/venv`, `.pth`-chained `/home/catid/video_data/env`, and `PYTHONPATH` overlay `/dev/shm/gb300_pydeps` (`89` installed distributions / `86` unique packages / `28,708` PEP 376 `RECORD`-hashed files).
  - Active Python environment on `gemini2`: `/home/catid/video_data/env` (`73` installed distributions / `24,990` PEP 376 `RECORD`-hashed files — **100% bit-for-bit `RECORD` SHA-256 identical** to `gemini1`'s `/home/catid/video_data/env`).
  - First-party codebases: `gb300_speedup_lab/` (`141` files, including `gmoe_vs_latentmoe/`), `gb300_frontier_archs/` (`95` files, including `moe_video/`).
  - Upstream read-only visibility: `b300_400m_scratch/` (`90` files), `hyena_attn_128m/` (`111` files).

---

## 1. Executive Verdict

| Surface | Status | `[P0]` | `[P1]` | `[P2]` | Summary |
|---|---|---:|---:|---:|---|
| Active Python Envs — `gemini1` (`exp4k_venv` + `video_data_env` + `gb300_pydeps`) | **PASS** | `0` | `0` | `2` | `28,708 / 28,708` `RECORD` SHA-256 exact match; `0` tampered/missing/unhashed/orphan `.py`/`.so`; `0` `direct_url.json`; `0` `sitecustomize.py`/`usercustomize.py`; `0` `pip.conf`/`uv.toml` extra-index confusion. |
| Active Python Env — `gemini2` (`/home/catid/video_data/env`, read-only SSH) | **PASS** | `0` | `0` | `1` | `24,990 / 24,990` `RECORD` SHA-256 exact match across `73` dists; `0` tampered/orphan `.py`/`.so`; `0` `sitecustomize.py`/`usercustomize.py`; `1` exact-SHA256 `setuptools` `distutils-precedence.pth`; **100% bit-for-bit identical `RECORD` SHA-256s vs `gemini1` `video_data_env`**; pinned in `env_integrity_manifest_gemini2.json`. |
| `gb300_speedup_lab/` + `gb300_frontier_archs/` | **PASS** | `0` | `0` | `2` | `0` `torch.load`, `0` `pickle`/`dill`/`cloudpickle`/`marshal`/`shelve`/`yaml.load`, `0` `trust_remote_code=True`, `0` unpinned HF downloads, `0` runtime `pip`/`uv`/`curl`/`torch.hub`, `0` `shell=True`, `0` bare `eval`/`exec`. `infra/env.sh` hardened (P2-1 & P2-2 fixed). |
| **New MoE Package (`gmoe_vs_latentmoe/` + `moe_video/`) for `8x B300` (`walnut`)** | **100% CLEAN** | `0` | `0` | `1` | Pure `torch` + `triton` + stdlib; zero external downloads, zero deserialization, zero `shell=True` (only minor `[P2]` shell quoting in `run_pilot.sh`). |
| Upstream Read-Only (`b300_400m_scratch/` + `hyena_attn_128m/`) | **ADVISORY** | `0` | `24` | `2` | `17` × `torch.load(..., weights_only=False)` (`1` in `b300_400m_scratch`, `16` in `hyena_attn_128m`); `7` × unpinned HF downloads lacking 40-char commit SHA `revision=`. |

---

## 2. Severity-Ranked Findings Inventory

### `[P0]` Critical — **0 Findings**
- Zero malicious `.pth` executable hooks, zero `sitecustomize.py`/`usercustomize.py`, zero `RECORD` SHA-256 tamper mismatches, zero orphan `.py`/`.so` injections, zero `trust_remote_code=True`, zero `LD_PRELOAD` injections, zero `curl | sh` pipes, zero active `.git/hooks/*`.

### `[P1]` High — **0 in `gb300_speedup_lab/` & `gb300_frontier_archs/`; 24 Advisory in Read-Only Upstream**

| ID | Location | Category | Detail & Impact | Remediation |
|---|---|---|---|---|
| **P1-1** | `b300_400m_scratch/src/second_opt/vos/train_vos.py:8182` *(read-only upstream)* | `torch_load_weights_only_false` | `--eval-only-checkpoint` executes `torch.load(ckpt_p, map_location="cpu", weights_only=False)`. Loading a tampered/untrusted `.ckpt` triggers arbitrary pickle RCE. | Migrate checkpoints to `safetensors` or load with `torch.load(..., weights_only=True)` + `torch.serialization.safe_globals(...)` allowlist for non-tensor metadata. |
| **P1-2** | `hyena_attn_128m/src/` *(read-only upstream, 16 call sites)* | `torch_load_weights_only_false` | `train_distill.py` (`L269, L1077, L2345, L2355, L2858`), `optim/model_soup.py` (`L355, L637`), `optim/ensemble_eval.py:207`, `optim/bench_train_opt.py:452`, `optim/test_wave{16..20}_distill.py` (`7` sites) call `torch.load(..., weights_only=False)`. | Same as P1-1: restrict checkpoints to tensor-only / `weights_only=True` or verify SHA-256 sidecar before loading trusted internal checkpoints. |
| **P1-3** | `b300_400m_scratch/scripts/download_data.py:102` *(read-only upstream)* | `hf_unpinned_download` | `hf_hub_download(repo_id="kjj0/finewebedu10B-gpt2", ...)` omits a pinned 40-char commit SHA `revision=` and has no SHA-256 verification of downloaded `.bin` shards (validates header magic/size/range only). | Pin exact 40-char commit SHA `revision="<sha>"`, verify downloaded shards against a committed `.sha256` manifest, and set `HF_HUB_OFFLINE=1` on training nodes. |
| **P1-4** | `b300_400m_scratch/scripts/download_evals.py:116,158` *(read-only upstream)* | `hf_unpinned_download` | `hf_hub_download(...)` for `gpt2` `tokenizer.json` and downstream eval assets omits pinned 40-char `revision=`. | Pin exact 40-char commit SHA `revision="<sha>"` per asset in `EVAL_ASSETS` and verify SHA-256 digests. |
| **P1-5** | `hyena_attn_128m/src/teacher/{dinov2_teacher.py:116,119, teacher_wrapper.py:296,300}` *(read-only upstream)* | `hf_unpinned_download` | `AutoModel.from_pretrained` / `Sam2VideoModel.from_pretrained` omit pinned `revision=<40-char-sha>`. `teacher_wrapper.py` also defaults `local_files_only` from arg only (does not check `HF_HUB_OFFLINE` env fallback like `dinov2_teacher.py:104`). | Enforce `HF_HUB_OFFLINE=1`, `local_files_only=True`, and pinned 40-char `revision=` SHA for offline teacher loading. |

### `[P2]` Medium / Hardening — **7 Actionable Improvements**

| ID | Location | Category | Detail | Concrete Fix |
|---|---|---|---|---|
| **P2-1** | `gb300_speedup_lab/infra/env.sh:14` | `shell_pythonpath_trailing_colon` | **FIXED (Round 2):** Replaced `${PYTHONPATH:-}` with `${PYTHONPATH:+:${PYTHONPATH}}` so sourcing `env.sh` with unset/empty `PYTHONPATH` never injects `""` (CWD) into `sys.path`. Covered by regression test in `test_supply_chain_hardening.py`. | **RESOLVED.** |
| **P2-2** | `gb300_speedup_lab/infra/env.sh:15-17` | `hf_hub_offline_unset` | **FIXED (Round 2):** Exported overridable defaults `HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"`, `TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"`, `HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"`. Covered by regression test in `test_supply_chain_hardening.py`. | **RESOLVED.** |
| **P2-3** | `gb300_speedup_lab/infra/env.sh:17`, `gpu_lock.sh:72` | `shell_world_writable_tmp_lock` | `GB300_GPU_LOCK=/tmp/gb300_gpu1.lock` lives in world-writable `/tmp` (symlink / lock-DoS surface on shared hosts). | Move lock file to user-owned `0700` directory (e.g., `/dev/shm/gb300_cache/gpu1.lock` or `${XDG_RUNTIME_DIR}/gb300_gpu1.lock`). |
| **P2-4** | `/dev/shm/gb300_pydeps` vs `exp4k_venv` & `video_data_env` | `package_shadowing_and_ephemeral_overlay` | `packaging==26.4` in `/dev/shm/gb300_pydeps` (on `PYTHONPATH`, highest precedence) shadows `packaging==26.3` in both `exp4k_venv` and `video_data_env`; `Pygments==2.21.0` is duplicated across `exp4k_venv` & `video_data_env`; two benign residual scripts (`bin/f2py`, `bin/numpy-config`) remain after `numpy` pruning; `/dev/shm` overlay is volatile `tmpfs`. | Consolidate into a single hash-locked venv (`uv sync --locked` / `requirements-gb300-locked.txt`) during the next maintenance window; remove orphan `bin/{f2py,numpy-config}` if overlay is rebuilt. |
| **P2-5** | `gb300_speedup_lab/gmoe_vs_latentmoe/run_pilot.sh:4,9,16-22` | `shell_strict_quoting` | Uses `set -u` instead of `set -euo pipefail`, and leaves `$PKG`, `$RUNS`, `$out`, `$LOCK`, `$PY` unquoted (word-splitting risk if `PKG` env override contains whitespace). | Use `set -euo pipefail` and double-quote `"$PKG"`, `"$RUNS"`, `"$out"`, `"$LOCK"`, `"$PY"`. |
| **P2-6** | `gb300_speedup_lab/fp8_trunk/cudnn_fp8_sdpa_probe.py:166-187` | `ctypes_cdll_fallback` | `_find_cudnn_lib_dir()` scans `sys.path` and falls back to bare `"libcudnn.so.9"` in `ctypes.CDLL(..., RTLD_GLOBAL)` if `nvidia.cudnn` is not found (safe today because `nvidia-cudnn-cu13` is RECORD-verified, but vulnerable to CWD hijacking if P2-1 is unfixed). | Fix P2-1 and validate `os.path.realpath(base_path)` resolves under a trusted site-packages or `/usr/lib` directory before `ctypes.CDLL`. |
| **P2-7** | `b300_400m_scratch/pyproject.toml` & `docs/*.md` *(read-only upstream)* | `unpinned_doc_installs` | `pyproject.toml` leaves `numpy`, `scipy`, `huggingface_hub`, `matplotlib`, `einops` unpinned (mitigated only when using `uv sync --locked` against `uv.lock`); `docs/speedup_frontier_systems_2026.md` & `docs/task_improvements.md` reference unpinned `pip install flash-attn-4` / `uv pip install tokenizers pyarrow`. | Always install via `uv sync --locked` / `pip install --require-hashes --only-binary=:all: -r gb300_speedup_lab/security/requirements-gb300-locked.txt`; never run ad-hoc unpinned `pip install` on training nodes. |

---

## 3. Startup-Hook (`.pth`, `sitecustomize.py`, `usercustomize.py`) Audit Table

| Site Root | File | Exec `import`? | SHA-256 | Verdict & Analysis |
|---|---|---:|---|---|
| `/home/catid/exp4k_stage/venv/lib/python3.13/site-packages` | `hnet_video.pth` | **No** (path-only) | `6f1bbebaaf479ae0c55ab728a9e16e3fb1e1b9661c8d81609bf31559d30c0381` | **ALLOWLISTED.** Points to `/home/catid/hnet/video` (`7` top-level items, `0` stdlib/site-packages name shadowing). |
| `/home/catid/exp4k_stage/venv/lib/python3.13/site-packages` | `video_data_env.pth` | **No** (path-only) | `a18f4811f31bef781bd01bc86d2957584b9bd0ba8113b1fae0a7558dc4dfb5e6` | **ALLOWLISTED.** Chains `/home/catid/video_data/env/lib/python3.13/site-packages` (`73` distributions, all audited below). |
| `/home/catid/video_data/env/lib/python3.13/site-packages` | `distutils-precedence.pth` | **Yes** (`setuptools` shim) | `2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224` | **ALLOWLISTED (EXACT SHA-256).** Standard `setuptools==84.2.1` `_distutils_hack.add_shim()` verified exact match in `setuptools-84.2.1.dist-info/RECORD`. Note: NOT executed by `exp4k_stage/venv/bin/python` because `site.addpackage()` does not recurse `.pth` inside `.pth`-added directories (verified `'_distutils_hack' in sys.modules == False`); executes only if `video_data/env/bin/python` is invoked directly. |
| `/dev/shm/gb300_pydeps` | *(none)* | — | — | **CLEAN** (`0` `.pth`, `0` customize hooks). |
| Stdlib (`/home/catid/.local/share/uv/python/cpython-3.13.15-.../lib/python3.13`) | `sitecustomize.py` / `usercustomize.py` | — | — | **CLEAN** (`0` files, `ENABLE_USER_SITE=False`, `include-system-site-packages = false`). |

---

## 4. Package Integrity & Provenance Summary (`89` Distributions / `28,708` Files)

| Environment | Distributions | `RECORD`-Verified Files | Hash/Size Mismatches | Missing / Unhashed | Orphan `.py`/`.so` | `direct_url.json` | Installer |
|---|---:|---:|---:|---:|---:|---:|---|
| `/dev/shm/gb300_pydeps` | 11 | 3,213 | 0 / 0 | 0 / 0 | 0 | 0 | `uv` (100%) |
| `/home/catid/exp4k_stage/venv` | 5 | 505 | 0 / 0 | 0 / 0 | 0 *(2 allowlisted `.pth`)* | 0 | `uv` (100%) |
| `/home/catid/video_data/env` (`gemini1`) | 73 | 24,990 | 0 / 0 | 0 / 0 | 0 | 0 | `uv` (100%) |
| **Total (`gemini1`)** | **89** (`86` unique) | **28,708** | **0 / 0** | **0 / 0** | **0** | **0** | **`uv` (100%)** |
| `/home/catid/video_data/env` (`gemini2`, read-only SSH) | 73 | 24,990 | 0 / 0 | 0 / 0 | 0 | 0 | `uv` (100%) |

- **`gemini1` ↔ `gemini2` `video_data_env` Parity:** Verified **0 package diffs, 0 version diffs, and 0 `RECORD` SHA-256 diffs** across all `73` distributions (`24,990` files) and `distutils-precedence.pth` (`sha256: 2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224`). `gemini2` has `0` `sitecustomize.py`/`usercustomize.py`, `0` `pip.conf`/`uv.toml`, `0` extra-index env vars, and `ENABLE_USER_SITE=False`.

- **Notable Package Provenance Verified:**
  - `httpcore2==2.16.0` & `httpx2==2.16.0`: Verified legitimate Pydantic Services Inc. (`https://github.com/pydantic/httpx2`, Tom Christie) distributions required by `huggingface_hub==2.4.0`.
  - `hf-xet==1.8.0`: Verified official HuggingFace (`https://github.com/huggingface/xet-core`) required by `huggingface_hub==2.4.0`.
  - `gdown==6.5.1`, `PySocks==1.7.1`, `truststore==0.10.5`, `cuda-pathfinder==1.8.6`, `annotated-doc==0.0.6`: All verified legitimate PyPI distributions required by `torchvision`, `requests`/`urllib3`, `huggingface_hub`, `cuda-bindings`, and `typer`.
- **Dependency-Confusion Surface:**
  - `0` `pip.conf` or `uv.toml` files found (`/etc`, `/etc/xdg`, `~/.pip`, `~/.config`, venv, repo).
  - `0` `PIP_EXTRA_INDEX_URL`, `UV_EXTRA_INDEX_URL`, `PIP_TRUSTED_HOST`, or `PIP_FIND_LINKS` env vars set.
  - `b300_400m_scratch/uv.lock` resolves 100% of external packages exclusively from `https://pypi.org/simple`.
- **Git & Hook Hygiene:**
  - `0` active hooks in `/home/catid/video_model/.git/hooks/` (only default `.sample` files).
  - Remote strictly SSH `git@github.com:catid/video_model.git`.

---

## 5. MoE Package Readiness Audit (`gmoe_vs_latentmoe/` & `moe_video/` for `8x B300` `walnut`)

Both new MoE packages were audited file-by-file:
- **`gb300_speedup_lab/gmoe_vs_latentmoe/`:** Imports strictly `torch`, `triton`, `pytest`, and Python stdlib (`argparse`, `collections`, `contextlib`, `copy`, `dataclasses`, `glob`, `inspect`, `json`, `math`, `os`, `re`, `subprocess`, `sys`, `time`, `types`, `typing`). `test_fused_router_sort.py:498` uses `subprocess.run([sys.executable, ...], shell=False)` with static args. Binary FineWeb shards in `moe_bench/data.py` are read via raw `torch.from_file` / byte header parsing (zero `pickle`, zero `np.load(..., allow_pickle=True)`, zero `torch.load`).
- **`gb300_frontier_archs/moe_video/`:** Imports strictly `torch`, `triton`, `pytest`, local modules (`gb300_frontier_archs`, `gb300_speedup_lab`, `second_opt`), and Python stdlib. Zero external downloads, zero deserialization, zero `subprocess`/`eval`/`exec`.
- **Verdict:** **APPROVED FOR `walnut` (`8x B300`)** — zero supply-chain blockers.

---

## 6. Hardening Tooling Delivered

All artifacts live cleanly under `gb300_speedup_lab/security/` and `gb300_speedup_lab/tests/`:

1. **`gb300_speedup_lab/security/verify_deps_integrity.py`** (100% stdlib, zero external deps):
   - `--verify-env`: Verifies all `28,708` live `RECORD` SHA-256 digests, detects tampered `.py`/`.so`, missing/unhashed files, `RECORD` path-traversal, orphan code files, unexpected `direct_url.json`, AND checks package versions + `RECORD` file SHA-256s against `env_integrity_manifest.json` (defeating simultaneous `.py` + `RECORD` tampering!).
   - Enforces fail-closed `.pth` + `sitecustomize.py`/`usercustomize.py` (files and package dirs) allowlist.
   - `--scan-repo`: AST + shell scanner enforcing zero unsafe deserialization (`torch.load` without `weights_only=True`, `pickle`/`dill`/`cloudpickle`/`marshal`/`shelve`/`joblib`, `np.load(..., allow_pickle=True)`, `yaml.load` without `SafeLoader`), zero `trust_remote_code=True`, zero unpinned HF downloads, zero runtime `pip`/`uv`/`torch.hub`, zero `shell=True`, zero bare/aliased `eval`/`exec`.
   - `--generate-manifest` & `--generate-lockfile`: Regenerates pinned manifests and wheel-only lockfiles offline.
2. **`gb300_speedup_lab/security/env_integrity_manifest.json`**: Pinned `gemini1` snapshot (`89` packages, `28,708` verified files, `3` exact-SHA256 allowlisted `.pth` entries, `0` customize hooks).
3. **`gb300_speedup_lab/security/env_integrity_manifest_gemini2.json`**: Pinned `gemini2` snapshot (`73` packages, `24,990` verified files, `1` exact-SHA256 allowlisted `setuptools` `distutils-precedence.pth`, `0` customize hooks — verified live `PASS` on `gemini2` via read-only SSH).
4. **`gb300_speedup_lab/security/requirements-gb300-locked.txt`**: Wheel-only hash-pinned lockfile (`57` Linux/universal packages, `401` PyPI wheel SHA-256 digests, zero sdist hashes — generated deterministically from `b300_400m_scratch/uv.lock`).
5. **`gb300_speedup_lab/tests/test_supply_chain_hardening.py`**: CPU-only pytest suite covering synthetic malicious `.pth`, `sitecustomize.py`/`sitecustomize/` hooks, `RECORD` & dual-`RECORD` tamper detection, orphan `.py`/`.so` injection, AST scanner coverage (including aliased imports and `model.eval()` non-false-positive checks), shell checks, `infra/env.sh` hardening regressions, `gemini2` manifest validation, lockfile validation, and live `gemini1` repo + env gates.

---

## 7. Host-by-Host Hardening Runbook (`gemini1`, `gemini2`, `walnut` `8x B300`)

### A. `gemini1` (`1x GB300`, live training host)
1. **Pre-flight gate before training launches** (`~4–9s` CPU-only, zero GPU usage):
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/catid/exp4k_stage/venv/bin/python \
     /home/catid/video_model/gb300_speedup_lab/security/verify_deps_integrity.py --all
   ```
2. **`gb300_speedup_lab/infra/env.sh` hardened (P2-1 & P2-2 applied):**
   - `PYTHONPATH` uses `${PYTHONPATH:+:${PYTHONPATH}}` (zero trailing `:` / CWD injection).
   - Exports overridable defaults `HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"`, `TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"`, `HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"`.
   - `GB300_GPU_LOCK=/tmp/gb300_gpu1.lock` preserved for compatibility with active GPU jobs; migrate to `/dev/shm/gb300_cache/gpu1.lock` during a quiet window when zero jobs hold `/tmp/gb300_gpu1.lock`.
3. **Next maintenance window (fixes P2-4):** Eliminate the ephemeral `/dev/shm/gb300_pydeps` overlay and dual-venv `.pth` chain by building a single locked venv using `requirements-gb300-locked.txt` (or `uv sync --project b300_400m_scratch --locked --extra dev`), then regenerate `env_integrity_manifest.json`.

### B. `gemini2` (`1x GB300`, secondary training & offline data/tracking/eval node — AUDITED PASS)
1. **Live audit complete & pinned in `gb300_speedup_lab/security/env_integrity_manifest_gemini2.json`:** `73` pkgs / `24,990` files exact `RECORD` SHA-256 match, `0 [P0]`, `0 [P1]`. Re-verify anytime via:
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/catid/video_data/env/bin/python \
     gb300_speedup_lab/security/verify_deps_integrity.py \
     --verify-env --manifest gb300_speedup_lab/security/env_integrity_manifest_gemini2.json
   ```
2. Export `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in all `tmux` worker and runner environments; never set `PIP_EXTRA_INDEX_URL` / `UV_EXTRA_INDEX_URL`.
3. Never run ad-hoc `pip install` without `--require-hashes --only-binary=:all:` or `uv sync --locked` / `uv sync --frozen --offline`.

### C. `walnut` (`8x B300`, production multi-GPU training host — read-only from here; apply locally on `walnut`)
1. **Verify `walnut:/home/catid/second/.venv` BEFORE promoting `gmoe_vs_latentmoe/` + `moe_video/`:**
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
     gb300_speedup_lab/security/verify_deps_integrity.py --verify-env --no-manifest --scan-repo
   ```
2. **Lock `walnut` installs strictly to verified binary wheels (zero sdist `setup.py` execution):**
   ```bash
   # Option 1 (uv — preferred; note: use --locked OR --frozen, never both):
   HF_HUB_OFFLINE=1 uv sync --project /home/catid/second --locked --extra dev
   # Option 2 (pip — air-gapped / strict hash enforcement):
   HF_HUB_OFFLINE=1 pip install --require-hashes --only-binary=:all: --no-deps \
     -r gb300_speedup_lab/security/requirements-gb300-locked.txt
   ```
3. **Pin `walnut` runtime env:** Export `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, avoid trailing `:` in `PYTHONPATH`, and snapshot a host-specific `walnut_env_manifest.json` via `--generate-manifest` to gate every multi-hour `8x B300` launch.
4. **Upstream checkpoint hardening (P1-1, P1-3, P1-4):** On `walnut`'s upstream `b300_400m_scratch`, migrate `train_vos.py:8182` from `weights_only=False` to `weights_only=True` (or `safetensors`) and pin 40-char HuggingFace commit SHAs in `scripts/download_data.py` and `scripts/download_evals.py`.
