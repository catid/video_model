# Track 2 Workstream 1 — Iso-Time Dual-Val Transfer Ablation Results

| Arm | Steps | Peak VRAM | Best Pri Raw `J&F` (Tag) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (Tag) | Best Cust Macro `J&F` (26 Dom) | Train Loss (Last-10) | Recompiles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `1200` | `54.08 GiB` | `37.89%` (ema_0.025) | `38.98%` | `39.23%` (ema_0.105) | `62.81%` (ema_0.025) | `1.2477` | `0` |
| `arm1_coswsd30` | `1194` | `54.08 GiB` | `38.15%` (ema_0.105) | `38.99%` | `39.53%` (ema_0.105) | `62.60%` (ema_0.105) | `1.4254` | `0` |
| `arm2_swa_only` | `1194` | `49.64 GiB` | `37.54%` (swa_90) | `38.86%` | `39.25%` (live) | `62.74%` (live) | `1.4178` | `0` |
| `arm3_low_wd_aux_lr` | `1202` | `54.08 GiB` | `38.21%` (ema_0.025) | `39.02%` | `39.85%` (ema_0.105) | `62.24%` (live) | `1.1448` | `0` |
| `arm4_progres3_safe` | `1228` | `54.09 GiB` | `39.14%` (live) | `39.58%` | `39.94%` (live) | `62.73%` (swa_90) | `1.4557` | `0` |
