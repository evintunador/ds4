#!/bin/sh
# Full 92-question ds4-eval CI baseline: seeds 1..3, seeded sampling
# (--temp 1.0 --tokens 8192), resumable after kills.
#
# Each seed's trace carries per-case "rng_state_after" checkpoints.  On
# start, any seed with a partial trace is continued from its last completed
# case via --case-sequence + --rng-state, which reproduces the exact token
# streams of an uninterrupted run.  Resumed segments append to the same
# .out/.trace files, so grep works across the whole seed.
#
# Run detached (survives terminal/agent teardown):
#   cd ~/dev/ds4_custom-batching && nohup sh tests/run_full92_ci.sh \
#     > tests/eval-ci/full92_runner.log 2>&1 & disown
set -e
cd "$(dirname "$0")/.."
OUT=tests/eval-ci
NCASES=92
mkdir -p "$OUT"

for seed in 1 2 3; do
  trace="$OUT/full92_seed$seed.trace"
  out="$OUT/full92_seed$seed.out"
  # Fold in any resume segment orphaned by a kill before its append step.
  if [ -f "$trace.part" ]; then
    cat "$trace.part" >> "$trace" && rm -f "$trace.part"
  fi
  done_cases=0
  rng_state=""
  if [ -f "$trace" ]; then
    last=$(grep '^rng_state_after: ' "$trace" | tail -1)
    if [ -n "$last" ]; then
      done_cases=$(printf '%s' "$last" | awk '{print $3}')
      rng_state=$(printf '%s' "$last" | awk '{print $5}')
    fi
  fi
  if [ "$done_cases" -ge "$NCASES" ]; then
    echo "===== full92 seed $seed already complete ($done_cases/$NCASES) ====="
    continue
  fi
  if [ "$done_cases" -gt 0 ]; then
    seq_list=$(awk -v a=$((done_cases + 1)) -v b=$NCASES \
      'BEGIN{for(i=a;i<=b;i++)printf "%s%d",(i>a?",":""),i}')
    echo "===== full92 seed $seed resume from case $((done_cases + 1)) rng $rng_state: $(date) ====="
    # ds4-eval exits nonzero when any question fails; that is data here,
    # not an error, so don't let set -e abort the remaining seeds.
    ./ds4-eval -m ds4flash.gguf --plain --tokens 8192 \
      --temp 1.0 --seed "$seed" --rng-state "$rng_state" \
      --case-sequence "$seq_list" --trace "$trace.part" \
      >> "$out" 2>&1 || true
    cat "$trace.part" >> "$trace" && rm -f "$trace.part"
  else
    echo "===== full92 seed $seed start: $(date) ====="
    ./ds4-eval -m ds4flash.gguf --plain --tokens 8192 \
      --temp 1.0 --seed "$seed" --trace "$trace" \
      > "$out" 2>&1 || true
  fi
  echo "===== full92 seed $seed segment done: $(date) ====="
done

echo "===== all seeds complete ====="
for seed in 1 2 3; do
  echo "seed $seed cases: $(grep -c '^rng_state_after: ' $OUT/full92_seed$seed.trace)"
done
