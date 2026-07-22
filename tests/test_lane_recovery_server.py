#!/usr/bin/env python3
"""Live-server integration test for lane-local batched-decode failure recovery.

Exercises the REAL ds4-server worker loop (not an emulation): boots a fresh
server per scenario on a scratch port with several session slots, fires
concurrent seeded chat completions so their decode phases batch, injects
failures via DS4_TEST_DECODE_BATCH_FAIL, and asserts the blast-radius and
telemetry contracts:

  baseline  no injection            -> all succeed (reference texts)
  grow      every batched call
            rejects relative lane 0 -> cascading exclusion, all succeed,
                                       texts byte-identical to baseline,
                                       batch_steps stays 0
  sticky    one SESSION persistently
            rejected (emulates the
            lane-local FFN path case)-> all succeed, texts byte-identical,
                                       batch_lane_rejects stays tiny (one
                                       exclusion plus at most one periodic
                                       re-probe per 64-step window — NOT one
                                       per generated token) and batch_steps
                                       keeps growing (survivors still
                                       batch) — this is the regression test
                                       for the reject-thrash/serial-
                                       degradation bug; also asserts the
                                       batch_excluded_now gauge returns to 0
                                       once every lane has retired
  solo      culprit's singleton
            fallback also fails     -> exactly one request errors, survivors
                                       byte-identical to baseline
  inflight  post-submission failure -> every batched request errors

Needs the GGUF and a Metal build of ./ds4-server.  Run from the repo root:
  python3 tests/test_lane_recovery_server.py [--model ds4flash.gguf]
Never sets the injection variable on a production server: it boots its own.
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

REQS = [
    {"seed": 7,  "content": "List three prime numbers greater than 100."},
    {"seed": 13, "content": "Name three rivers in Europe."},
    {"seed": 29, "content": "Give three chemical elements that are liquid at room temperature or close to it."},
]

FAILURES = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILURES.append(msg)


class Server:
    def __init__(self, args, inject):
        self.args = args
        self.inject = inject
        self.base = f"http://127.0.0.1:{args.port}"

    def __enter__(self):
        env = dict(os.environ)
        env["DS4_LOCK_FILE"] = os.path.join(self.args.scratch, "lane-recovery-smoke.lock")
        env.pop("DS4_TEST_DECODE_BATCH_FAIL", None)
        if self.inject:
            env["DS4_TEST_DECODE_BATCH_FAIL"] = self.inject
        name = (self.inject or "baseline").replace(":", "_")
        self.log = open(os.path.join(self.args.scratch, f"lane-recovery-{name}.log"), "w")
        self.proc = subprocess.Popen(
            [self.args.server_bin, "-m", self.args.model, "--ctx", "8192",
             "--sessions", "3", "--port", str(self.args.port)],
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

    def chat(self, spec):
        body = json.dumps({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": spec["content"]}],
            "max_tokens": 96,
            "temperature": 1.0,
            "seed": spec["seed"],
        }).encode()
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read())
            choice = data["choices"][0]
            return {"ok": choice.get("finish_reason") != "error",
                    "finish": choice.get("finish_reason"),
                    "text": choice["message"]["content"]}
        except urllib.error.HTTPError as e:
            return {"ok": False, "finish": f"http {e.code}", "text": ""}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "finish": f"exc {type(e).__name__}", "text": ""}

    def run(self, n_reqs):
        with ThreadPoolExecutor(n_reqs) as ex:
            futs = [ex.submit(self.chat, r) for r in REQS[:n_reqs]]
            results = [f.result() for f in futs]
        slots = json.loads(urllib.request.urlopen(self.base + "/v1/slots", timeout=10).read())
        return results, slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default="./ds4-server")
    ap.add_argument("--model", default="ds4flash.gguf")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--scratch", default="/tmp")
    args = ap.parse_args()

    print("=== baseline (no injection, 3 concurrent) ===")
    with Server(args, None) as srv:
        base, slots = srv.run(3)
    for i, r in enumerate(base):
        check(r["ok"], f"baseline req{i} completes (finish={r['finish']})")
    if FAILURES:
        print("baseline failed; aborting")
        sys.exit(1)
    check(slots.get("batch_steps", 0) > 0, "baseline actually batched (batch_steps > 0)")

    print("=== grow: every batched call pre-flight-rejected ===")
    with Server(args, "0:0:grow") as srv:
        res, slots = srv.run(3)
    for i, r in enumerate(res):
        check(r["ok"], f"grow req{i} completes")
        check(r["text"] == base[i]["text"], f"grow req{i} text byte-identical to baseline")
    check(slots.get("batch_steps", -1) == 0, "grow: no batched step ever succeeded")
    check(slots.get("batch_lane_rejects", 0) >= 1, "grow: rejects counted in telemetry")

    print("=== sticky: one session persistently rejected (FFN-path emulation) ===")
    with Server(args, "1:1:sticky") as srv:
        res, slots = srv.run(3)
    for i, r in enumerate(res):
        check(r["ok"], f"sticky req{i} completes")
        check(r["text"] == base[i]["text"], f"sticky req{i} text byte-identical to baseline")
    rejects = slots.get("batch_lane_rejects", -1)
    # 96 tokens / 64-step re-probe window => 1 exclusion + at most ~2 re-probe
    # rejects.  The pre-fix thrash was one reject per generated token (~95).
    check(1 <= rejects <= 4,
          f"sticky: culprit excluded, not re-rejected per step (rejects={rejects})")
    check(slots.get("batch_steps", 0) >= 10,
          f"sticky: survivors kept batching (batch_steps={slots.get('batch_steps')})")
    check(slots.get("batch_excluded_now", -1) == 0,
          "sticky: exclusion gauge back to 0 after all lanes retired")

    print("=== solo: culprit's singleton fallback also fails ===")
    with Server(args, "1:1:solo") as srv:
        res, slots = srv.run(3)
    n_err = sum(1 for r in res if not r["ok"])
    check(n_err == 1, f"solo: exactly one request errors (got {n_err})")
    for i, r in enumerate(res):
        if r["ok"]:
            check(r["text"] == base[i]["text"], f"solo survivor req{i} byte-identical to baseline")
    check(slots.get("batch_inflight_failures", -1) == 0, "solo: no in-flight failure recorded")

    print("=== inflight: post-submission batch failure ===")
    with Server(args, "0:1:inflight") as srv:
        res, slots = srv.run(2)
    n_err = sum(1 for r in res if not r["ok"])
    check(n_err == 2, f"inflight: both batched requests error (got {n_err})")
    check(slots.get("batch_inflight_failures", 0) >= 1, "inflight: failure counted in telemetry")

    print("=== RESULT ===")
    if FAILURES:
        for f in FAILURES:
            print("FAIL:", f)
        sys.exit(1)
    print("lane-recovery server integration: all scenarios OK")


if __name__ == "__main__":
    main()
