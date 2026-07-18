#!/bin/sh
# Run the batch-parity harness across context-length regimes.
#
# Different code paths only activate at different context lengths -- most
# importantly the indexer top-k mask, which is trivially all-allowed until a
# lane's compressed-row count exceeds DS4_N_INDEXER_TOP_K (512 rows == ~2048
# tokens of context for ratio-4 layers).  A short-fixture parity pass can
# therefore PASS while never executing the indexer scoring path at all.
# One regime per order of magnitude:
#
#   short  ~320-token prompts, ctx 512    (tests/batch-fixtures/lanes)
#   mid    ~3.5k-token prompts, ctx 4096  (tests/batch-fixtures/lanes-4k)
#   32k    ~30k-token prompts, ctx 36864  (tests/batch-fixtures/lanes-32k,
#          opt-in: DS4_PARITY_32K=1; CPU prefill takes a long time, cached
#          in the state file after the first run)
#
# Each regime runs twice -- default threads and --threads 1 -- because the
# bitwise parity claim must be thread-count invariant.
#
# Fixtures are the machine owner's own transcripts (gitignored); extract with:
#   tests/batch-fixtures/extract_fixtures.py                # short
#   ... --lanes 8 --max-chars 15000  --min-chars 10500  --seed 43 --out tests/batch-fixtures/lanes-4k
#   ... --lanes 4 --max-chars 135000 --min-chars 110000 --seed 44 --include-tools \
#       --out tests/batch-fixtures/lanes-32k
# (--include-tools: text-only transcripts top out ~50k chars; real 32k-token
#  conversations are agentic tool loops, which is also what production sees.)

set -e
cd "$(dirname "$0")/.."
make ds4_batch_parity

fail=0
run_regime() {
    name="$1"; dir="$2"; ctx="$3"; maxp="$4"
    if [ ! -f "$dir/manifest.txt" ]; then
        echo "SKIP regime $name: $dir/manifest.txt missing (run extract_fixtures.py)"
        return
    fi
    for threads in "" "1"; do
        targs=""
        [ -n "$threads" ] && targs="--threads $threads"
        echo "=== regime $name ctx=$ctx max-prompt=$maxp threads=${threads:-auto} ==="
        if ! ./ds4_batch_parity --fixtures "$dir" --ctx "$ctx" --max-prompt "$maxp" \
                --state "$dir/bp_regime.state" $targs; then
            fail=1
        fi
    done
}

run_regime short tests/batch-fixtures/lanes      512   320
run_regime mid   tests/batch-fixtures/lanes-4k   4096  3600
if [ "${DS4_PARITY_32K:-0}" = "1" ]; then
    run_regime 32k tests/batch-fixtures/lanes-32k 36864 30000
fi

exit "$fail"
