# QA Before Releases

This is the release gate for DwarfStar.  Run it before tagging or pushing a
release build.  The goal is not to prove every code path exhaustively; it is to
exercise the paths that have historically regressed: Metal graph inference,
CUDA, ROCm, SSD streaming, distributed execution, disk KV cache, server APIs, and the
agent TUI/tool state machine.

Do not run multiple huge model processes at the same time.  Record the commit,
hardware, GGUF file, context size, and any non-default flags for every manual
run.

Preferred release test hosts:

- CUDA / DGX Spark: `toor@192.168.0.180`.
- Metal / distributed Mac testing: `mac-m5max-it` and `mac-m5max-us`.
- ROCm: The Strix Halo system at antirez@strixhalo (Framework Desktop).

The Mac hosts have DNS entries and are reached through an internet VPN.  They
are connected to each other over WiFi and also through a Thunderbolt 5
point-to-point link.  The TB5 route is the preferred distributed-inference
network when it is available, but it can be fragile and sometimes only works
when `ds4` is executed in the foreground.  Prefer these machines for release
testing, especially distributed inference.  Local fallback testing on this
machine is acceptable when needed; it is an M3 Max with 128 GB RAM.
The Strix Halo system is reachable via the VPN as well and has a local WiFi
address in the same lan of the M5 Max systems. The CUDA hosts are in a
different remote lan and are accessible via a different VPN active
in this system.

## 1. Repository And Build Sanity

- Start from a clean tree except intentional release notes:
  `git status --short`.
- Build the normal local target:
  `make clean && make`.
- Build CPU-only binaries as a compile check only:
  `make clean && make cpu`.
  WARNING: `make cpu` overwrites the `ds4`/`ds4-server`/`ds4-eval` binaries
  in place with CPU-only builds, and a later `make <target>` will NOT relink
  them (the binary is newer than the unchanged Metal objects, so make says
  "up to date").  A CPU `ds4-eval` silently fails the q1-q4 pinned-count gate
  with plausible-looking PASSED lines at different token counts — check for
  the `ds4: Metal device ...` banner before trusting any on-model run, and
  `rm` the binaries (or `make clean && make`) after a CPU compile check.
- Run whitespace checks before committing:
  `git diff --check`.
- Confirm `./ds4 --help`, `./ds4-server --help`, and `./ds4-agent --help` render
  cleanly, with readable section colors and no broken wrapping.

## 2. Core Regression Tests

- Run the default suite:
  `make test`.
- Run the vector checks explicitly after any tokenizer, template, KV, kernel,
  quantization, or prompt-rendering change:
  `./ds4_test --logprob-vectors`
  and `./ds4_test --local-golden-vectors`.
- Run server tests when HTTP, SSE, prompt rendering, cache policy, or tool-call
  replay changed:
  `./ds4_test --server`.
- Run `./ds4-eval --self-test-extractors`.

## 2b. Batched CPU Decode Parity (fork-only)

The lane-batched CPU decode kernels (`ds4_batch_decode.inc` and friends)
carry a BITWISE parity contract against the B=1 path.  That claim is
per-binary: any compiler upgrade, CFLAGS change, or edit to CPU decode
kernels, quantization helpers, or the batch driver invalidates previous
runs.

- Quick gate (also run it after any toolchain change):
  `make batch-parity-check`
  This runs the harness twice -- default threads and `--threads 1` -- because
  the bitwise claim must be thread-count invariant.
- Full sweep before promoting batched decode anywhere user-facing:
  `tests/run_batch_parity_regimes.sh`
  This covers every batch size 1..8 (duplicate-fixture lanes and NULL-logits
  lanes included) at BOTH the short and ~4k-token context regimes, each at
  two thread counts.  The mid regime is load-bearing: the indexer top-k
  scoring path is dead code below ~2048 tokens of context, so short-fixture
  parity alone can pass without ever executing it.  Set `DS4_PARITY_32K=1`
  to add the (slow) 32k regime.
- Fixtures come from the machine owner's own transcripts
  (`tests/batch-fixtures/extract_fixtures.py`) and are gitignored; re-extract
  on a new machine before running.
- Downstream smoke test (needs only the GGUF, no fixtures):
  `make ds4_batch_eval && ./ds4_batch_eval`
  runs a fixed 10-question GPQA/SuperGPQA subset through the production
  path, the batch driver at B=1, and grouped lanes with EOS retirement, and
  asserts EXACT generated-token-stream equality across all three.  The
  graded score is informational; a score difference is by definition a
  stream divergence, i.e. a parity bug.

## 2c. Metal Continuous-Batching Gate

Run this gate for changes to Metal decode graphs, session batching, scheduler
integration, or fused/decomposed batch kernels.  Keep correctness runs separate
from timing runs, and record hardware and thermal conditions for timing.

- Build the relevant binaries: `make ds4-server ds4_test ds4-eval`.
- Run isolated primitives and exact engine referees:
  `./ds4_test --metal-kernels`,
  `./ds4_test --metal-session-batch`,
  `./ds4_test --metal-session-batch-4k`, and
  `./ds4_test --metal-session-batch-fault` (lane-local failure recovery: an
  injected per-lane fault — `DS4_TEST_DECODE_BATCH_FAIL` — must error only
  the culprit lane while every survivor's logits stay bitwise identical to
  an uninjected run).
- Run the live-server recovery integration (real worker loop, not the
  engine-level emulation): `python3 tests/test_lane_recovery_server.py`.
  It boots its own throwaway servers on a scratch port and asserts, per
  injected failure mode, HTTP-visible blast radius, byte-identical survivor
  outputs vs an uninjected baseline, and the /v1/slots batch_* recovery
  counters — including the sticky-rejection regression (a persistently
  rejected lane must be excluded — re-probed once per 64-step window, never
  once per token — and decode singleton alongside, never degrade the whole
  batch to serial).
- Known coverage gap (deliberate): no test drives a REAL compressed-KV grow
  allocation failure through metal_graph_grow_comp's rollback — the "grow"
  injection fires just before the real pre-grow loop.  The rollback's
  transactionality (alloc-all-new -> copy -> swap; failure frees new
  buffers, old stay live) rests on code review; injecting real GPU
  allocation failures would mean instrumenting ds4_gpu_tensor_alloc, judged
  riskier than the coverage it buys.  Revisit if that allocator grows a
  test seam for other reasons.
- Run the balanced-order timings (not the default correctness suite):
  `./ds4_test --metal-session-batch-timing` and
  `./ds4_test --metal-shared-gate-up-batch-timing`.
- Run server and generation-vector checks:
  `./ds4_test --server`,
  `./ds4_test --logprob-vectors`, and
  `./ds4_test --local-golden-vectors`.
- Run the answer extractor gate: `./ds4-eval --self-test-extractors`.
- Run the deterministic four-question integration check:
  `./ds4-eval -m ds4flash.gguf --plain --questions 4 --tokens 8192 --temp 1.0 --seed 1`.
  The gate is **4/4**: q1 `PASSED`/1724/`B`, q2 `PASSED`/439/`C`, q3
  `PASSED`/840/`70`, q4 `PASSED`/6946/`C`.  GREEN as of 2026-07-19 (owner
  delegated the color call after reviewing the investigation).  History: the
  old `--temp 0 --tokens 2048` form went red on 2026-07-18; investigation
  showed a double harness artifact, not a model regression — (1) argmax
  decoding loops forever on q1 (it derives `B`≈81.6yr repeatedly and never
  commits, even at 8192 tokens with the forced `</think>` escape), and (2)
  the old token-count table was recorded upstream in May on other hardware,
  ~68 engine commits before our fork base, so exact counts could never
  reproduce.  q1 and q4 both pass under seeded sampling.  Since 2026-07-19
  each case draws from its own `(seed, case)`-derived RNG stream (per-case
  splitmix64 reseed), so any `--case-sequence` subset reproduces the exact
  per-case streams of a full run — verified byte-identical both run-to-run
  and subset-vs-full.  The baseline table in README.md is
  machine/build/model-pinned; re-record it (with determinism + subset spot
  checks) after any engine-numerics change or upstream sync instead of
  chasing stale counts.
- Downstream quality tiers (design, 2026-07-19): (1) parity referees prove
  batch==B=1 bitwise at the logits level; (2) the q1-q4 gate above pins the
  B=1 stack's exact token streams; (3) the full 92-question B=1 run
  (`tests/run_full92_ci.sh`, traces in `tests/eval-ci/`) is the accuracy
  baseline; (4) a future B>1 batched eval must reproduce (3) token-for-token
  per question (same per-case RNG + bitwise kernels — any discordant case is
  a batching bug); (5) across intentional numerics changes, compare paired
  per-question outcomes (McNemar-style) against a seed-variance noise floor
  measured with extra seeds (`SEEDS="1 2 3" tests/run_full92_ci.sh`).
- Tier-3 baseline RECORDED 2026-07-19 (seed 1, temp 1.0, tokens 8192, same
  machine/build/model pin as the q1-q4 table): **67/92 (72.8%)** in 4h14m —
  AIME2025 13/25, GPQA Diamond 17/25, SuperGPQA 21/25, COMPSEC 16/17.
  26 cases hit the 8192 cap; 19 of the 25 failures are cap-hits (mostly
  AIME long derivations), only ~6 finished and answered wrong. The cap is
  therefore load-bearing for the score: comparisons are valid only at the
  same --tokens budget. Naive 95% binomial CI on the aggregate is ±9pts —
  regression checks should use the paired per-question outcomes from the
  stored trace, not the aggregate. Cases 1-4 of the stored trace reproduce
  the q1-q4 gate table exactly (per-case RNG cross-check).
- Tier-4 batched eval VALIDATED 2026-07-19: `ds4-eval --batch 8` over all
  92 cases is **byte-identical per case** to the tier-3 B=1 trace
  (`tests/compare_eval_traces.py`, 92/92 EXACT), same 67/92 score by
  construction. Wall 3h17m vs B=1 4h14m = **1.29x** aggregate on the real
  workload (32.0 vs 24.9 tok/s over 379,791 identical generated tokens),
  beating the 1.26x balanced-synthetic engine number despite lane churn,
  serial admission prefills, and a two-lane straggler tail. Re-run the
  batch-vs-B=1 compare after any batching-path change; it is the
  downstream batching gate.
- The 32k continuous-batching regime remains deferred; it is not a blocker for
  the current Metal development gate.  Record that deferral explicitly rather
  than implying it was run.

## 3. Metal Flash Path

Use the normal Flash GGUF that 128 GB users run.

- One-shot CLI:
  `./ds4 -m ds4flash.gguf --ctx 32768 --nothink -p "Explain C pointers in one paragraph."`
- Thinking and max-thinking prompts:
  run one short coding prompt with default thinking and one with max thinking.
- Long-context recall:
  run the long name/number or archive recall test used for catching attention
  and MoE routing drift.
- Logprob sanity:
  `./ds4 --nothink --temp 0 --dump-logprobs /tmp/ds4-logprobs.json --logprobs-top-k 20 -p "..."`
  and inspect that the continuation is sane.
- Speed sanity:
  run `ds4-bench` with `speed-bench/promessi_sposi.txt` and compare prefill,
  generation speed, and KV bytes with the last known good numbers for the same
  machine.

## 4. Metal PRO Path

PRO support is experimental, but release builds must not break it silently.

- If a PRO-capable machine is available, run a short PRO q2 prompt and verify
  the correct template, thinking behavior, and endpoint aliases.
- For PRO Q4 distributed builds, test only on the intended high-memory machines.
- If PRO cannot be run locally, at least build all binaries and review changes
  touching model shape, tensor lookup, routed expert mapping, template logic,
  and KV payload compatibility.

## 5. SSD Streaming

SSD streaming is a capacity path, so test both correctness and user experience.

- Flash q2/q2-q4 streaming:
  `./ds4 -m ds4flash.gguf --ssd-streaming --ssd-streaming-cache-experts 32GB -p "..."`
- Regression test mixed-quant Flash SSD streaming. Use the mixed q2/q4 GGUF
  with boosted Q4 routed-expert layers and a prompt long enough to exercise the
  selected-address prefill path; it must not fail with "model range is not
  covered by mapped model views":
  `./ds4 -m gguf/DeepSeek-V4-Flash-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-fixed.gguf --ssd-streaming --ssd-streaming-cache-experts 16GB --ctx 4096 --tokens 1 --nothink --prompt-file /tmp/ds4_600tok_prompt.txt`.
- Cold streaming measurement:
  run once with `--ssd-streaming-cold` and verify no deadlock, missing expert,
  or impossible slowdown.
- Confirm startup reports cache budget and that generation does not stall on
  repeated expert misses for a small interactive prompt.
- If streaming cache internals changed, test the same prompt twice and compare
  first-token/logprob sanity between runs.

## 6. CUDA / DGX Spark

Before a release, ask the user for CUDA access if it is not already configured.
Use the DGX Spark / GB10 host `toor@192.168.0.180`.  Do not claim CUDA is
release-ready without this pass.

- Fetch or push the exact release commit to the CUDA machine.
- Build:
  `make clean && make cuda-spark`.
- Run:
  `make cuda-regression`.
- Run a short CLI prompt with the Flash GGUF and record generation t/s.
- Run a longer prompt that exercises routed experts past a few thousand tokens.
- If CUDA Q4, distributed, streaming hooks, tensor span loading, or model cache
  code changed, test the specific GGUF and split mode that uses that path.
- Verify that any CUDA-only warning fixes are also clean on macOS and do not
  change Metal behavior.

## 7. ROCm / Strix Halo

Use the Strix Halo Framework Desktop via the VPN hostname `strixhalo`
(`antirez@strixhalo`).  This host validates the ROCm backend; do not use it as
a substitute for CUDA or Metal release testing.

- Fetch or push the exact release commit to the Strix Halo machine.
- Build:
  `make clean && make strix-halo`.
- Use the q2 Flash imatrix GGUF for release smoke tests:
  `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf`.
- Do not use the mixed q2-q4 or Q4 Flash GGUFs for routine Strix Halo QA yet.
  They are dangerous on this machine for now because the ROCm path can hit
  system OOM instead of failing cleanly.
- Run a short CLI prompt:
  `./ds4 -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf --ctx 4096 --nothink -p "Reply with exactly: OK"`.
- Run one longer prompt if ROCm kernels, backend hooks, tensor loading, model
  cache, KV cache, or graph prefill code changed.
- Record startup memory/cache messages, prefill speed, generation speed, and
  whether the backend reports `ROCm backend initialized`.

## 8. Distributed Inference

Distributed code has regressed around route setup, KV snapshots, request IDs,
and split model loading.  Test it whenever distributed, KV, session, or model
loading code changes.

- Prefer `mac-m5max-it` and `mac-m5max-us` for Metal distributed tests.  Use the
  TB5 point-to-point link when it is working; otherwise note that the run used
  WiFi/VPN routing.
- Start workers first, then the coordinator.
- Test a small prompt and a longer prompt.
- Verify the coordinator waits for a complete route and exits cleanly.
- Verify `Ctrl+C` returns control after the current distributed token or chunk
  drains.
- Save and restore a distributed KV snapshot if that code changed.
- If CUDA distributed is relevant, test across the CUDA hosts and record
  generation speed, not just "it works".

## 9. Disk KV Cache

Disk KV cache bugs are high impact for server users.

- Start the server with:
  `./ds4-server --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192`.
- Run the same request twice and verify the second request hits cache.
- Fill the cache enough to trigger eviction; verify the newly-written entry is
  not evicted and useful anchors are retained.
- Test rejection of incompatible checkpoints when model, quantization, context,
  or raw/compressed KV layout changes.
- Test stripped agent sessions: `/strip <id>` then `/switch <id>` should rebuild
  by prefill and render sane history.

## 10. Server APIs

The server must keep compatibility across OpenAI, Responses, and Anthropic
clients.

- `GET /v1/models/deepseek-v4-flash` and `GET /v1/models/deepseek-v4-pro`
  should both serve whichever GGUF is loaded.
- Test OpenAI chat completion, OpenAI Responses, and Anthropic messages.
- Test SSE streaming with thinking enabled and disabled.
- Test keepalive during long prefill and confirm clients do not time out.
- Test `--trace` and confirm rendered prompts, cache decisions, generated text,
  and tool-parser events are useful without leaking unrelated state.

## 11. ds4-agent

The agent is the most stateful component.  Test it manually, not only by build.

- Startup banner, status bar, help, `/power`, `/save`, `/list`, `/switch`,
  `/history`, `/compact`, `/new`, `/del`, and `/strip`.
- Ctrl+C during generation, during prefill, during a web fetch, and during a
  long tool call.  After `Stopped by user`, typing a new prompt must work.
- Queue messages while the model is busy.  Queued messages must not skip tool
  execution; after tool results, the queued user text must be provided.
- Read/search/edit/write tools:
  create a temp project, ask for edits, verify old/new and `[upto]` anchored
  edits fail safely on ambiguous matches and do not require retyping whole files.
- Real coding edit loop:
  delete `/tmp/mymandel`, ask ds4-agent to create a small C ASCII Mandelbrot
  program there, build and run it, then in a second user turn ask for a small
  modification that should naturally use the edit tool, such as changing the
  ASCII character ramp or output dimensions.  Verify the agent edits the
  existing file instead of rewriting the whole project, and that the final
  program still builds and runs.
- Bash tools:
  test short output, large output truncation, non-zero exit output, long-running
  jobs, `bash_status`, and `bash_stop`.
- Web tools:
  `google_search` and `visit_page` should ask for visible Chrome approval with
  timeout, open pages without stealing focus when possible, extract Markdown,
  close tabs, and handle consent/privacy walls as tool errors the model can see.
- TUI:
  test multiline prompt editing, history navigation, queued prompt display,
  status bar fill to terminal width, syntax highlighting in Markdown/code blocks,
  and SSH/remote terminal flicker.

## 12. Download Script And Model Files

- Test `download_model.sh` in a temporary directory so local weights are not
  overwritten.
- Test one Flash target and one PRO target enough to verify URL, resume, Hugging
  Face CLI/curl behavior, file naming, and symlink policy.
- Verify legacy removed targets fail clearly.
- Verify README model names match the script and Hugging Face repository.

## 13. Performance And Power

- Run `ds4-bench` on the release machine and compare with tracked CSV baselines.
- Test `--power 100` is not throttled.
- Test `--power 50` visibly reduces duty cycle in CLI, server, agent, eval, and
  bench where practical.
- Confirm context buffer size, raw KV rows, compressed KV rows, and mmap behavior
  match expectations for 32k, 100k, and any release-advertised context size.

## 14. Release Sign-off

Do not sign off until:

- macOS Metal Flash passed.
- CUDA was tested on the CUDA machine or the release notes explicitly say CUDA
  was not validated.
- ROCm was tested on Strix Halo or the release notes explicitly say ROCm was
  not validated.
- Disk KV cache was exercised.
- Server API streaming was exercised.
- Agent interruption and tool loops were exercised manually.
- Speed is within expected variance for the same hardware and model.
- Any skipped item is written down with the reason.
