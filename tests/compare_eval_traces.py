#!/usr/bin/env python3
"""Compare two ds4-eval traces per case, ignoring order and timing.

Usage: compare_eval_traces.py REF.trace GOT.trace

Blocks are matched by case number; timestamp_unix/elapsed_sec lines and
the N-of-M denominator in the CASE header are normalized away.  Exit 0
when every case present in REF matches GOT byte-for-byte (and vice
versa); prints a per-case verdict otherwise.  This is the batching
quality check: with per-case RNG and bitwise lane-batched kernels, a
--batch N trace must reproduce a B=1 trace exactly.
"""
import re
import sys


def blocks(path):
    txt = open(path).read()
    out = {}
    for m in re.finditer(
            r"^===== CASE (\d+)/\d+ (.*?) =====\n(.*?)(?=^===== |^case_complete: |\Z)",
            txt, re.S | re.M):
        num = int(m.group(1))
        body = re.sub(r"^(timestamp_unix|elapsed_sec): .*\n", "",
                      m.group(3), flags=re.M)
        out[num] = (m.group(2), body)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref, got = blocks(sys.argv[1]), blocks(sys.argv[2])
    bad = 0
    for num in sorted(set(ref) | set(got)):
        if num not in ref:
            print(f"case {num}: only in GOT"); bad += 1
        elif num not in got:
            print(f"case {num}: only in REF"); bad += 1
        elif ref[num] != got[num]:
            print(f"case {num}: DIFF"); bad += 1
            r, g = ref[num][1].splitlines(), got[num][1].splitlines()
            for i, (a, b) in enumerate(zip(r, g)):
                if a != b:
                    print(f"  first differing line {i}:\n  REF {a[:160]!r}\n  GOT {b[:160]!r}")
                    break
            else:
                print(f"  line counts differ: ref {len(r)} got {len(g)}")
    n = len(set(ref) & set(got))
    if bad:
        print(f"MISMATCH: {bad} case(s) differ ({n} compared)")
        sys.exit(1)
    print(f"EXACT: all {n} cases byte-identical (modulo timing lines)")


if __name__ == "__main__":
    main()
