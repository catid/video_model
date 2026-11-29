# Track 2 Claim Lock: `gb300_frontier_archs/`

- **Track**: Track 2 — `gb300_frontier_archs/` (GB300 Frontier Architectures, Transfer Schedules, Optimizer & Iso-Time Dual-Val Ablations)
- **Status**: CLAIMED / LOCKED
- **Host**: `gemini1`
- **GPU**: `NVIDIA GB300 256GB (CUDA_VISIBLE_DEVICES=1)` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Claimed At (UTC)**: `2026-11-29T03:36:57Z`
- **Base Commit**: `f73502915d0a5fd40e645b61650ca0b453de7bad`
- **Claimed By**: `bench-verifier` (on behalf of `gemini1` swarm after completing Track 1 `gb300_speedup_lab/` core deliverables S0–S7 & A1–A9)

## Lock Scope & Non-Modification Invariant
- This host/swarm now owns Track 2 (`gb300_frontier_archs/`) in addition to Track 1 (`gb300_speedup_lab/`), after confirming via `git fetch origin main` that no sibling host had claimed `gb300_frontier_archs/`.
- `b300_400m_scratch/` and `hyena_attn_128m/` remain strictly read-only baselines and will NOT be modified.
- All GPU jobs on `gemini1` continue to serialize strictly via `gb300_speedup_lab/infra/gpu_lock.sh` with Track 1 Wave 3 verifications prioritized.
