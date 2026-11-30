#!/usr/bin/env bash
# Shared runtime environment for Track 1 (gb300_speedup_lab) on gemini1 (1x NVIDIA GB300 256GB, GPU 1).
# Usage: source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export NCCL_NVLS_ENABLE=0

export TORCHINDUCTOR_CACHE_DIR=/dev/shm/gb300_cache/inductor
export TRITON_CACHE_DIR=/dev/shm/gb300_cache/triton
export TMPDIR=/dev/shm/gb300_cache/tmp
export XDG_CACHE_HOME=/dev/shm/gb300_cache/xdg

export PYTHONPATH="/home/catid/video_model:/home/catid/video_model/b300_400m_scratch/src:/dev/shm/gb300_pydeps${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export GB300_PYTHON=/home/catid/exp4k_stage/venv/bin/python
export GB300_VOS_DATA=/dev/shm/gb300_vos
export GB300_GPU_LOCK=/tmp/gb300_gpu1.lock

mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TMPDIR}" "${XDG_CACHE_HOME}" 2>/dev/null || true
