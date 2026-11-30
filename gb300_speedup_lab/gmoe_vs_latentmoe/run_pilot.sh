#!/usr/bin/env bash
# T128 FineWeb pilot runner. Each run acquires the GPU lock separately (others' short tests interleave).
# Usage: run_pilot.sh <phase>   phase = lrsweep | main | seeds
set -u
PKG=${PKG:-/home/catid/video_model/gb300_speedup_lab/gmoe_vs_latentmoe}
PY=/home/catid/exp4k_stage/venv/bin/python
RUNS=${RUNS:-/dev/shm/moe_2611_36205/runs}
LOCK=${LOCK:-/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh}
mkdir -p $RUNS
BS=16; SEQ=2048
TOK_PER_STEP=$((BS*SEQ))

run() {  # name config steps lr seed [extra...]
  local name=$1 cfg=$2 steps=$3 lr=$4 seed=$5; shift 5
  local out=$RUNS/$name
  mkdir -p $RUNS
  if [ -f $out/final.json ] && [ -f $out/log.jsonl ]; then
    # only skip if the finished run used the SAME config/lr/steps/seed
    if head -1 $out/log.jsonl | python3 -c "import json,sys; d=json.loads(sys.stdin.readline())['args']; \
sys.exit(0 if (d['config'].endswith('$cfg.json') and float(d['lr'])==float('$lr') and int(d['steps'])==$steps \
and int(d['seed'])==$seed) else 1)"; then echo "skip $name (done, args match)"; return; fi
    echo "ERROR: $out exists with different args"; exit 3
  fi
  echo "[$(date +%T)] start $name"
  (cd $PKG && $LOCK --mem-max 120G --mem-high 100G -- $PY -m moe_bench.train --config configs/$cfg.json \
      --steps $steps --batch $BS --seq $SEQ --lr $lr --seed $seed --shards 4 --eval-every 500 --eval-batches 20 \
      --log-every 25 --out $out "$@" > $out.log 2>&1)
  local rc=$?
  echo "[$(date +%T)] end $name rc=$rc $(grep -o '"val_loss": [0-9.]*' $out/final.json 2>/dev/null)"
  (( rc == 0 )) || exit $rc
}

case "${1:-}" in
  lrsweep)
    S=$((50000000 / TOK_PER_STEP))
    for lr in 6e-4 1.2e-3 2.4e-3; do run lr_fg_$lr t128_fg $S $lr 0; done ;;
  main)
    LR=${LR:?set LR}
    S=$((200000000 / TOK_PER_STEP))
    for arm in t128_gmoe_g4 t128_latent_a4 t128_latent_a4_aligned t128_fg t128_dense; do run ${arm}_s0 $arm $S $LR 0; done ;;
  seeds)
    LR=${LR:?set LR}
    S=$((200000000 / TOK_PER_STEP))
    for seed in 1 2; do for arm in t128_gmoe_g4 t128_latent_a4 t128_latent_a4_aligned; do run ${arm}_s$seed $arm $S $LR $seed; done; done ;;
  arms)  # run_pilot.sh arms <config>:<seed> [<config>:<seed> ...]   (200M tokens each, LR from env)
    LR=${LR:?set LR}
    S=$((200000000 / TOK_PER_STEP))
    shift
    for spec in "$@"; do cfg=${spec%%:*}; seed=${spec##*:}; run ${cfg}_s$seed $cfg $S $LR $seed; done ;;
  one)  # run_pilot.sh one <run_name> <config> <seed> [extra train args...]   (TOKENS env, default 200M; LR from env)
    LR=${LR:?set LR}
    S=$((${TOKENS:-200000000} / TOK_PER_STEP))
    name=$2; cfg=$3; seed=$4; shift 4
    run $name $cfg $S $LR $seed "$@" ;;
  isotime)  # run_pilot.sh isotime <config> <seed> <budget_s>   (matched wall-clock training time)
    LR=${LR:?set LR}
    run ${2}_s${3}_isotime${4} $2 1000000 $LR $3 --time-budget-s $4 ;;
  *) echo "usage: $0 lrsweep|main|seeds|arms|isotime"; exit 2 ;;
esac
