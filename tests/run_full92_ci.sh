#!/bin/sh
# Full 92-question ds4-eval CI baseline: seeded sampling (--temp 1.0
# --tokens 8192), resumable after kills.  Default is seed 1 only; set
# SEEDS="1 2 3" for a multi-seed noise-floor run.
#
# Every case samples from an RNG stream derived from (seed, case), so any
# subset reproduces the exact per-case token streams of a full run.  Each
# seed's trace carries a "case_complete: N" marker per finished case; on
# start, a partial seed is continued from the case after its last marker
# via --case-sequence.  Resumed segments append to the same .out/.trace
# files, so grep works across the whole seed.
#
# Run detached (survives terminal/agent teardown):
#   cd ~/repos/evintunador/ds4_custom-batching && nohup sh tests/run_full92_ci.sh \
#     > tests/eval-ci/full92_runner.log 2>&1 & disown
set -e
cd "$(dirname "$0")/.."
OUT=tests/eval-ci
NCASES=92
mkdir -p "$OUT"

for seed in ${SEEDS:-1}; do
  trace="$OUT/full92_seed$seed.trace"
  out="$OUT/full92_seed$seed.out"
  # Fold in any resume segment orphaned by a kill before its append step.
  if [ -f "$trace.part" ]; then
    cat "$trace.part" >> "$trace" && rm -f "$trace.part"
  fi
  done_cases=0
  if [ -f "$trace" ]; then
    last=$(grep '^case_complete: ' "$trace" | tail -1)
    [ -n "$last" ] && done_cases=$(printf '%s' "$last" | awk '{print $2}')
  fi
  if [ "$done_cases" -ge "$NCASES" ]; then
    echo "===== full92 seed $seed already complete ($done_cases/$NCASES) ====="
    continue
  fi
  if [ "$done_cases" -gt 0 ]; then
    seq_list=$(awk -v a=$((done_cases + 1)) -v b=$NCASES \
      'BEGIN{for(i=a;i<=b;i++)printf "%s%d",(i>a?",":""),i}')
    echo "===== full92 seed $seed resume from case $((done_cases + 1)): $(date) ====="
    # ds4-eval exits nonzero when any question fails; that is data here,
    # not an error, so don't let set -e abort the remaining seeds.
    ./ds4-eval -m ds4flash.gguf --plain --tokens 8192 \
      --temp 1.0 --seed "$seed" \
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

echo "===== all requested seeds processed ====="
for seed in ${SEEDS:-1}; do
  echo "seed $seed cases: $(grep -c '^case_complete: ' $OUT/full92_seed$seed.trace 2>/dev/null || echo 0)"
done
