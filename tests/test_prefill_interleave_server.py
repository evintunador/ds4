#!/usr/bin/env python3
"""Live-server integration test for cooperative chunked-prefill interleave
(TODO 3, phase A: ds4_session_yield_fn / worker_prefill_yield).

Exercises the REAL ds4-server worker loop: boots a fresh server on a scratch
port, fires a big cold-prefill request and a small request concurrently, and
asserts the user-visible property from docs/DESIGN.md's validation bar --

  "a small request completes at normal latency and byte-identical while a
   big prefill is in flight"

by comparing DS4_PREFILL_INTERLEAVE_ALPHA at its production default (1.0)
against 0 (the documented rollback lever, clean disable). With alpha=0 the
small request must wait out the whole big prefill; at the default it should
finish close to its solo baseline latency, and its text must be
byte-identical in all three conditions (solo / concurrent-alpha0 /
concurrent-alpha-default) since interleaving must not perturb sampling.

DS4_METAL_PREFILL_CHUNK is set small (512) so a several-thousand-token
prompt crosses many chunk boundaries without needing a huge/hot prompt.

Needs the GGUF and a Metal build of ./ds4-server. Run from the repo root:
  python3 tests/test_prefill_interleave_server.py [--model ds4flash.gguf]
Never sets DS4_LOCK_FILE or the port to a live value: boots its own scratch
instance only.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

SMALL = {"seed": 11, "content": "Name three rivers in South America."}
# ~6000 tokens of varied filler so it crosses many 512-token chunk boundaries
# without any single sentence repeating verbatim (avoids degenerate caching).
_PARAS = [
    "The history of {0} spans many centuries, shaped by trade, migration, and "
    "the slow accumulation of institutions that outlast any single ruler.",
    "In {0}, seasonal weather patterns have long dictated the rhythm of "
    "agriculture, from the planting of staple grains to the timing of harvest "
    "festivals.",
    "Engineers studying {0} note that its infrastructure reflects decisions "
    "made decades ago, when materials and expected loads were both very "
    "different.",
    "Linguists tracing the dialects of {0} find loanwords that mark centuries "
    "of contact with neighboring regions, each layer legible to a trained ear.",
]
_TOPICS = [
    "the river delta", "the mountain passes", "the coastal cities", "the inland plains",
    "the old trade routes", "the border markets", "the northern forests", "the southern plateau",
    "the harbor towns", "the desert crossings", "the highland farms", "the river ports",
]


def big_prompt(target_tokens=6000):
    # ~0.75 tokens/word rough heuristic; overshoot slightly then let the
    # server's own tokenizer/ctx budget be the real bound.
    words_needed = int(target_tokens / 0.7)
    out = []
    words = 0
    i = 0
    while words < words_needed:
        para = _PARAS[i % len(_PARAS)].format(_TOPICS[i % len(_TOPICS)])
        out.append(para)
        words += len(para.split())
        i += 1
    return ("Read the following background material, then in one short "
            "sentence name the single most-mentioned geographic feature.\n\n"
            + " ".join(out))


BIG = {"seed": 5, "content": big_prompt()}

FAILURES = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILURES.append(msg)


class Server:
    def __init__(self, args, alpha):
        self.args = args
        self.alpha = alpha
        self.base = f"http://127.0.0.1:{args.port}"

    def __enter__(self):
        env = dict(os.environ)
        env["DS4_LOCK_FILE"] = os.path.join(self.args.scratch, "prefill-interleave-smoke.lock")
        env["DS4_METAL_PREFILL_CHUNK"] = "512"
        env["DS4_PREFILL_INTERLEAVE_ALPHA"] = str(self.alpha)
        self.log = open(os.path.join(self.args.scratch, f"prefill-interleave-alpha{self.alpha}.log"), "w")
        self.proc = subprocess.Popen(
            [self.args.server_bin, "-m", self.args.model, "--ctx", "16384",
             "--sessions", "2", "--port", str(self.args.port)],
            env=env, stdout=self.log, stderr=self.log)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={self.proc.returncode}")
            try:
                urllib.request.urlopen(self.base + "/v1/models", timeout=2)
                return self
            except Exception:
                time.sleep(1)
        self.proc.kill()
        raise RuntimeError("server did not come up")

    def __exit__(self, *exc):
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()
        time.sleep(2)

    def chat(self, spec, max_tokens=48):
        body = json.dumps({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": spec["content"]}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "seed": spec["seed"],
        }).encode()
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = json.loads(r.read())
            choice = data["choices"][0]
            return {"ok": choice.get("finish_reason") != "error",
                    "finish": choice.get("finish_reason"),
                    "text": choice["message"]["content"],
                    "wall_s": time.time() - t0}
        except urllib.error.HTTPError as e:
            return {"ok": False, "finish": f"http {e.code}", "text": "", "wall_s": time.time() - t0}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "finish": f"exc {type(e).__name__}", "text": "", "wall_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default="./ds4-server")
    ap.add_argument("--model", default="ds4flash.gguf")
    ap.add_argument("--port", type=int, default=8897)
    ap.add_argument("--scratch", default="/tmp")
    args = ap.parse_args()

    print("=== solo small request (baseline, alpha=1.0, no concurrent big prefill) ===")
    with Server(args, 1.0) as srv:
        solo_small = srv.chat(SMALL)
    check(solo_small["ok"], f"solo small completes (finish={solo_small['finish']})")
    print(f"  solo small wall_s={solo_small['wall_s']:.1f} text={solo_small['text']!r}")
    if FAILURES:
        print("solo baseline failed; aborting")
        sys.exit(1)

    print("=== concurrent, alpha=0 (interleave disabled: documented rollback state) ===")
    with Server(args, 0.0) as srv:
        with ThreadPoolExecutor(2) as ex:
            f_big = ex.submit(srv.chat, BIG, 8)
            time.sleep(0.3)  # let the big prefill actually start first
            f_small = ex.submit(srv.chat, SMALL)
            big0, small0 = f_big.result(), f_small.result()
    check(big0["ok"], f"alpha=0 big completes (finish={big0['finish']})")
    check(small0["ok"], f"alpha=0 small completes (finish={small0['finish']})")
    check(small0["text"] == solo_small["text"], "alpha=0 small text byte-identical to solo baseline")
    print(f"  alpha=0: big wall_s={big0['wall_s']:.1f} small wall_s={small0['wall_s']:.1f}")
    # With interleaving off, the small request's own prefill+decode cannot even
    # start until the whole big prefill call returns -- it cannot finish
    # meaningfully before the big one does.
    check(small0["wall_s"] >= big0["wall_s"] * 0.8,
          f"alpha=0 small is blocked behind the big prefill (small={small0['wall_s']:.1f}s, "
          f"big={big0['wall_s']:.1f}s)")

    print("=== concurrent, alpha=default (1.0): interleave engaged ===")
    with Server(args, 1.0) as srv:
        with ThreadPoolExecutor(2) as ex:
            f_big = ex.submit(srv.chat, BIG, 8)
            time.sleep(0.3)
            f_small = ex.submit(srv.chat, SMALL)
            big1, small1 = f_big.result(), f_small.result()
    check(big1["ok"], f"alpha=default big completes (finish={big1['finish']})")
    check(small1["ok"], f"alpha=default small completes (finish={small1['finish']})")
    check(small1["text"] == solo_small["text"], "alpha=default small text byte-identical to solo baseline")
    print(f"  alpha=default: big wall_s={big1['wall_s']:.1f} small wall_s={small1['wall_s']:.1f}")
    # The headline claim: interleaving lets the small request finish well
    # before the big prefill does, unlike the alpha=0 case above.
    check(small1["wall_s"] < big1["wall_s"] * 0.5,
          f"alpha=default small finishes well ahead of the big prefill (small={small1['wall_s']:.1f}s, "
          f"big={big1['wall_s']:.1f}s)")
    # Fairness: interleaving must not blow past the documented ~2x worst-case
    # prefill stretch (checked loosely here; the tight bound is per-chunk,
    # this is just a sanity ceiling for a passing scratch run).
    check(big1["wall_s"] < big0["wall_s"] * 2.5,
          f"alpha=default big prefill stretch stays in a sane range vs alpha=0 "
          f"({big1['wall_s']:.1f}s vs {big0['wall_s']:.1f}s)")

    print("=== RESULT ===")
    if FAILURES:
        for f in FAILURES:
            print("FAIL:", f)
        sys.exit(1)
    print("prefill-interleave server integration: all scenarios OK")


if __name__ == "__main__":
    main()
