#!/usr/bin/env bash
set -euo pipefail

EPOCHS=100
SEEDS=(0 100)

run_one() {            # run_one NAME SEED [extra flags...]
  local name=$1 seed=$2; shift 2
  local out="output/${name}_seed${seed}"
  if [[ -f "$out/DONE" ]]; then echo "skip $out"; return; fi
  mkdir -p "$out"
  python run.py train --epochs "$EPOCHS" --seed "$seed" --output "$out" "$@" \
    2>&1 | tee "$out/log.txt"
  touch "$out/DONE"
}

for seed in "${SEEDS[@]}"; do
  run_one noaug    "$seed"
  run_one aug      "$seed" --augment
  run_one depth1   "$seed" --augment --layer 1
  run_one depth3   "$seed" --augment --layer 3
  run_one patch8   "$seed" --augment --patch 8
  run_one pos_none "$seed" --augment --pos none
  run_one pos_sin  "$seed" --augment --pos sincos
  run_one aug_cosine "$seed" --augment --schedule cosine
done
echo "all done"