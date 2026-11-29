#!/usr/bin/env bash
# Exclusive GPU 1 lock + OOM-guarded runner for Track 1 (gb300_speedup_lab) on gemini1.
# Usage:
#   /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh [--mem-max SIZE] [--mem-high SIZE] [--timeout SEC] [--] <cmd> [args...]
#
# Defaults:
#   GB300_MEM_MAX=160G   (hard cgroup v2 cap; GB300 unified memory has 744 GiB RAM, Swap: 0B)
#   GB300_MEM_HIGH=128G  (cgroup v2 high watermark)
#   GB300_OOM_ADJ=500    (killed before tmux/sshd/agy=0)
#   GB300_LOCK_TIMEOUT=0 (0 = wait until lock free; set >0 seconds to fail fast)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/env.sh"

MEM_MAX="${GB300_MEM_MAX:-160G}"
MEM_HIGH="${GB300_MEM_HIGH:-128G}"
OOM_ADJ="${GB300_OOM_ADJ:-500}"
LOCK_TIMEOUT="${GB300_LOCK_TIMEOUT:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mem-max)
      MEM_MAX="${2:?--mem-max requires a value}"
      shift 2
      ;;
    --mem-max=*)
      MEM_MAX="${1#*=}"
      shift
      ;;
    --mem-high)
      MEM_HIGH="${2:?--mem-high requires a value}"
      shift 2
      ;;
    --mem-high=*)
      MEM_HIGH="${1#*=}"
      shift
      ;;
    --oom-adj)
      OOM_ADJ="${2:?--oom-adj requires a value}"
      shift 2
      ;;
    --oom-adj=*)
      OOM_ADJ="${1#*=}"
      shift
      ;;
    --timeout)
      LOCK_TIMEOUT="${2:?--timeout requires seconds}"
      shift 2
      ;;
    --timeout=*)
      LOCK_TIMEOUT="${1#*=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "[gpu_lock] Usage: gpu_lock.sh [--mem-max SIZE] [--mem-high SIZE] [--timeout SEC] [--] <cmd> [args...]" >&2
  exit 2
fi

LOCK_FILE="${GB300_GPU_LOCK:-/tmp/gb300_gpu1.lock}"
GUARD="/home/catid/hnet/video/safe_run_guarded.sh"

FLOCK_ARGS=()
if [[ "${LOCK_TIMEOUT}" != "0" ]]; then
  FLOCK_ARGS=(-w "${LOCK_TIMEOUT}")
fi

exec flock "${FLOCK_ARGS[@]}" "${LOCK_FILE}" \
  "${GUARD}" --mem-max "${MEM_MAX}" --mem-high "${MEM_HIGH}" --oom-adj "${OOM_ADJ}" -- \
  "$@"
