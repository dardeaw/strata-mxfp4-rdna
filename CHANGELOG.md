# Changelog

## v0.8.6 — Beginner Defaults: 252K Context, 5.5 GiB Park — 2026-12-28

Release [`v0.8.6`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.6).
Source: `main` on top of v0.8.5. Corrects the v0.8.5 beginner-default pick:

- Default `--ctx` is now 258048 tokens (252K) instead of 8192, so a fresh
  `ncx serve` opens at a usable long-context window out of the box.
- `NCX_MUX_PARK_MIB=5632` (5.5 GiB) joins the RDNA4 coded defaults: parked
  conversations keep their host KV copy across slot swaps, so alternating
  between two full-length conversations no longer cold-prefills the evicted
  one (a 433K-token conversation needs ~4.4 GiB parked).
- `NCX_KV_RESIDENT` returns to the champion 32768; all other RDNA4 coded
  defaults from v0.8.5 are unchanged.

## v0.8.5 — Joint DMTP Mux Drafting + RDNA4 Coded Champion Defaults — 2026-12-28

Release [`v0.8.5`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.5).
Source: `main` on top of v0.8.4. All numbers: RX 9070 16 GB (`gfx1201`),
NemoChonk-Nano-95B-A7B (`ncx` serve, `--parallel 4`).

### Joint DMTP-5 mux drafting (merged from `feat/ncx-mux-joint-mtp`)

- Joint draft cost planner (`PlanJointDrafts`) and `mtp_forward_mux`:
  concurrent requests draft in one cost-planned pass instead of serializing
  behind one another.
- `--parallel` prompt prefix cache on top of the v0.8.4 solo-serve reuse fix;
  parked conversations resume from host-held KV + checkpoints.
- Measured: single-stream decode ~76-84 tok/s, 4-way concurrent aggregate
  ~117 tok/s; 96k-token two-turn session resumes with 96025/96056 cached
  tokens (0.9 s vs 25.4 s cold).

### RDNA4 champion perf.conf becomes coded defaults

- The measured gfx1201 environment (grouped prefill, resident KV pool,
  prefill defer/stage, joint spec CPU experts) now applies at engine startup
  on RDNA4 for unset variables; explicit env still wins and
  `NCX_CHAMPION_DEFAULTS=0` opts out. Without it, `--parallel` silently
  serialized (42 tok/s single, ~40 tok/s aggregate).
- Beginner default `NCX_KV_RESIDENT` raised 32768 -> 131072 tokens
  (~1.25 GiB VRAM): a fresh deploy reaches the champion mux behavior with
  the expert pool still dominant; `--ctx 262144` remains the documented
  default context.

## v0.8.4 — NemoChonk Prompt Prefix Cache That Actually Hits — 2026-12-27

Release [`v0.8.4`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.4).
Source: `main` on top of v0.8.3. All numbers: RX 9070 16 GB (`gfx1201`),
NemoChonk-Nano-95B solo serve (`ncx_serve.inc`).

### Prompt Prefix Reuse (`ncx` solo serve)

The checkpoint/resume machinery existed but never fired in production
(`cache_n=0` on every request of a long session). Four compounding
causes, all fixed in `engine/src/nemochonk/ncx/ncx_serve.inc`:

- **Unstable prompt tail**: the end-of-prompt checkpoint ends with the
  template suffix, whose tokenization shifts once the prompt is no
  longer the last turn (BPE merges across the junction; measured
  divergence begins 2 tokens before the prompt end), so it is never a
  prefix of the next turn. There is now a checkpoint 8 tokens before
  the prompt end (`tail_ckpt`); the final 8 tokens are re-forwarded.
- **Checkpoint grid 32768 -> 4096 tokens**: most prompts had no
  mid-prefill checkpoint at all. On the PCIe-bound prefill path a
  4096-token chunk takes seconds, so the ~33 MiB GDP-state snapshot
  sync per checkpoint is noise there.
- **Miss no longer clears the cache**: a miss used to `cks.clear()`,
  destroying the other conversation's still-valid prefix. Checkpoints
  now survive and `prune()` drops the ones this request's KV overwrote;
  shared system/tools heads resume across interleaved requests.
- **Image requests checkpoint too**: a session with one old image in
  its history re-encodes it every turn and previously never saved or
  resumed checkpoints. Image checkpoints are now gated on an FNV-1a
  signature of the encoded image embeddings (same images resume,
  different images take the full-prefill path); resume advances
  `img_next` past the rows the forwarded prefix already consumed.

Measured on a production session (one image in its history):
101,131-token prompt cold in 229.9 s; the next turn reused 101,358
tokens, forwarded 837 new tokens in 2.77 s (prefill 83x faster).
Synthetic checks: same-image extension resumes, a different image
correctly refuses. For long interleaved sessions raise
`--max-ckpts` (e.g. 96): the default 12 covers only the newest
~48k tokens of checkpoints at the 4096 grid.

## v0.8.3 — Joint Draft Planner (`STRATA_JOINT_PLAN=1`) & C1-C4 Benchmarks — 2026-12-26

Release [`v0.8.3`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.3).
Source: `main` on top of v0.8.2. All numbers: RX 9070 16 GB (`gfx1201`).

### Speculative Decoding (`generate.cpp`)
- **Opt-in cost-model joint draft planner (`STRATA_JOINT_PLAN=1`)** for
  concurrent `batch_df2` verification windows, ported from MBufo Inkling
  `v1.6.0`'s `PlanJointDrafts`:
  - Allocates spare verify rows greedily across active lanes to maximize
    expected tokens per millisecond using `ExpectedAccept(confidence)` and a
    configurable linear cost model (`STRATA_JOINT_PASS_BASE`,
    `STRATA_JOINT_PASS_SLOPE`, `STRATA_JOINT_DRAFT_BASE`,
    `STRATA_JOINT_DRAFT_SLOPE`).
  - Tracks a per-slot EMA of the confidence chain (`STRATA_JOINT_EMA`, default
    `0.7`) and applies exponential-backoff probe throttling (`4 -> 32` windows)
    for lanes that repeatedly receive zero draft rows.
  - Default remains off (`STRATA_JOINT_PLAN=0`), preserving existing behavior.
  - RX 9070, Qwen4-35B-A3B DFlash2 (`--batch 4`, temp 0, even split vs
    `STRATA_JOINT_PLAN=1`): draft `emit` time dropped `6.86 -> 2.06 ms/window`
    (`-70%`), total window time `34.14 -> 25.74 ms` (`-24.6%`), C1 acceptance
    `37.6% -> 50.5%`, C1 `110.7 -> 119.3 tok/s`, C2 `149.4 -> 152.7 tok/s`,
    C4 `170.4 -> 171.0 tok/s` (peak `181.0`).

### Concurrent Benchmarks (C1-C4, 4 distinct coding prompts, 384 tok, temp 0, mean of 3, wall incl. prefill)
- **Qwen4-35B-A3B MTP (`--batch 4`)**: C1 `126.7`, C2 `176.7`, C3 `199.6`,
  C4 `207.6 tok/s` (slowest stream: `126.7 / 88.3 / 66.5 / 51.9`).
- **Flash-Next 125B MTP (`--batch 4`, 32K KV, mmap, adaptive tier)**: C1
  `43.8`, C2 `58.3`, C3 `66.0`, C4 `64.0 tok/s` (`77.9%` MTP acceptance,
  `51.5%` VRAM hit rate, zero OOM).
- **NemoChonk `ncx` joint DMTP-5 (`feat/ncx-mux-joint-mtp` branch)**: kept on
  a separate branch rather than overwriting `v0.8.2`'s own `ncx_mux.inc`
  multi-request MTP implementation. Measured on RX 9070 with `perf.conf` +
  `--dmtp5`: C1 `79.8`, C2 `102.5`, C3 `102.0`, C4 `104.7 tok/s` (same coding
  prompts, 384 tok, mean of 3).

## v0.8.2 — Mistral 5 Nano: MTP at Any Temperature and with Several Requests — 2026-12-25

Release [`v0.8.2`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.2).
Source: `main` on top of v0.8.1. All numbers: RX 9070 16 GB (`gfx1201`).

### Mistral 5 Nano
- **MTP drafts at any temperature.** Until now only requests at temperature 0
  drafted. A draft is accepted only when the token drawn from the model's own
  distribution is that draft, so the sampling is unchanged. RX 9070, one
  request, temperature 0.4: prose 62.1 -> 77.7 tok/s, Fibonacci 58.0 -> 73.4.
  `NCX_SPEC_SAMPLED=0` turns it off.
- **MTP drafts with several requests at once.** Every running request has its
  own drafter state; the drafts of all requests are made in one pass and checked
  in the same step, as many as their measured cost allows (up to 8 rows a step).
  RX 9070, coding prompts, all streams together, against the build before: 2
  requests 91.0 -> 102.5 tok/s, 3: 106.8 -> 114.8, 4: 115.0 -> 120.3; one
  request is unchanged. `NCX_SPEC_MUX=0` turns it off.
- `DONE` and `/metrics` now report the MTP drafts offered and accepted.

## v0.8.1 — Faster Short Prompts for Flash Next, INT8 on RDNA3 — 2026-12-25

Release [`v0.8.1`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.1).
Source: `main` on top of v0.8.0. All numbers: RX 9070 16 GB (`gfx1201`). Nothing
in this release has run on an RDNA3 card.

### Qwen3.8-Flash-Next
- **A long context no longer slows down short prompts as much.** With
  `--kv-resident` the K/V of the whole `--max-context` is page-locked at the
  start. The cells a conversation has not reached now hold experts that the RAM
  budget left out (up to 1.6 GiB at 262K), and they leave before the K/V needs
  the cells. On by default on AMD cards; `STRATA_KV_RAM_SHARE=0` turns it off.
- RX 9070, 62 GB RAM, 262K context, against `v0.8.0`: 2K 310 -> 471 tok/s,
  4K 569 -> 815, 8K 1,223 -> 1,666, 16K 2,297 -> 2,648; 32K to 210K within 2%.
  Part of this comes from `--resident-budget-gib 50` instead of 48: at 48 the
  sharing alone gives 362 / 648 / 1,389 / 2,165 tok/s.
- `STRATA_KV_RAM_CHECK=1` (diagnostic) compares the shared experts with the
  model files at each request.

### Qwen4-35B-A3B
- **MXFP4 experts can use the INT8 matrix-core kernels on RDNA3** with
  `STRATA_PF_FUSED=1 STRATA_PF_FUSED_MXFP4=1 STRATA_PF_F16=0`. Until now only
  RDNA4 took them; without `STRATA_PF_F16=0` RDNA3 uses its FP16 kernels, and
  without `STRATA_PF_FUSED_MXFP4=1` the older, slower path. **Not yet run on an
  RDNA3 card:** both kernels pass the reference test in an emulation of the RDNA3
  data layout on an RX 9070.
- New test `hip_prefill_fused_iq_mxfp4`: MXFP4 prompt experts against reference
  values. It is the first thing to run on an RDNA3 card.

### Mistral 5 NemoChonk Nano
- **The INT8 prompt kernels now also have an RDNA3 / RDNA3.5 version** (experts
  and trunk; `NCX_GRP_I8=3`, `NCX_TRUNK_I8=1` with `NCX_WMMA_GEMM=1`). RDNA3 has
  no FP8 matrix instruction, so INT8 is the fast path there. **Not yet run on an
  RDNA3 card:** it compiles for gfx1100 / gfx1101, and an emulation of the RDNA3
  data layout on an RX 9070 gives the same text as the RDNA4 kernels. Without
  these settings RDNA3 keeps the FP16 kernels.
- `NCX_GRP_FP8` and `NCX_EXPERT_IU4` are ignored with a message on cards other
  than RDNA4. Their kernels are empty there, so the output would have been wrong.

## v0.8.0 — Concurrent NemoChonk, Faster Prefill, Qwen4 Always Thinks — 2026-12-25

Release [`v0.8.0`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.8.0).
Source: `main` on top of v0.7.14. All numbers: RX 9070 16 GB (`gfx1201`), cold K/V,
`bench_protocol.py`; the full tables are in the README.

### Behaviour change
- **Qwen4-35B-A3B always thinks.** A request that turns thinking off
  (`enable_thinking: false`, `reasoning_effort: none`, Anthropic's
  `thinking: disabled`) or a server started with thinking off now runs at
  `low`. Without thinking the model wrote its reasoning into the answer in
  long agent chats and went on from that text in the next turns.

### NemoChonk-Nano-95B-A7B (Mistral 5 Nano)
- **Concurrent requests** (`--parallel N`): all running requests decode in one
  mixed batch and prompts share prefill time fairly. Aggregate with 1 / 2 / 3 /
  4 requests: 74.4 / 91.0 / 105.7 / 116.1 tok/s.
- **Prefill**: 32K 3,973 tok/s, 128K 3,699 tok/s, 250K 3,056 tok/s (v0.7.11's
  README table: 1,789 tok/s at 32K, with the Compact pack at a 128K context).
- **Chats with pictures** keep their prefix cache with `--parallel`, and a
  picture already seen is not encoded again. A follow-up on a 12K-token chat
  with two pictures answers in 0.5 s.
- The README says which model files to download.

### Qwen4-35B-A3B
- MTP drafts for every batch slot. Aggregate with 1 / 2 / 3 / 4 requests:
  162.1 / 164.0 / 180.4 / 187.6 tok/s.
- Prefill: 32K 5,663 tok/s, 128K 5,299 tok/s, 250K 4,771 tok/s. Decode numbers in
  the README now include low thinking.
- Restored: serving a `.strata` build on the standalone `strata-q4-lite`
  engine (GEN keys, start arguments, pictures), lost in the 2026-12-20 merge.

### Qwen3.8-Flash-Next
- **The model file loads again.** Since the 2026-12-20 merge the engine refused
  a GGUF that carries its own MTP layer, the file the README recommends.
- **Long prompts on a PC with 64 GB RAM**: 64K 2,532 tok/s, 128K 2,584 tok/s,
  210K 2,407 tok/s (1,998 / 2,165 / 2,195 with the engine build and settings
  this PC had before). Layer-major prompts (`STRATA_PREFILL_LAYER_MAJOR=1
  STRATA_LM_HIP=1`) now run the fused int8 kernels on AMD cards, so each expert
  is read once per 32K tokens.
- **Far shorter GPU pauses**: with `STRATA_UNBUFFERED_LOAD=1` the expert reads bypass
  the page cache. The longest pause in a run went from 29 s to 2.5 s.
- New `STRATA_LEND_RESERVE=0..100` (opt-in): how much of the expert cache lent
  to a prompt also stays in RAM. 100 was fastest for prompts here.
- Prompts below 32K and decode are slower than the `v0.6.0` README table, which
  we could not reproduce on this PC; the README has the new numbers.

### CPU: AVX-VNNI for MXFP4
- Experts on the CPU use AVX-VNNI on Intel Arrow Lake and other CPUs that have
  it but no AVX-512. Bit-identical; 26-41% faster per core on cached data. With
  all cores RAM is the limit, and decode did not get measurably faster.
  `STRATA_NO_MXFP4_VNNI=1` turns it off.

### Server fixes, every model
- **Thinking budgets work again.** The Simplified-to-Traditional converter held
  back the last characters of every text, so `reasoning_budget_tokens` never
  ended a thought, a forced tool call after thinking was never opened, and a
  reply ending in broken tool-call markup was never written again. It holds
  back only text that may still become a longer dictionary word.
- The JSON-lines output of a runtime start is JSON only; importing the server no longer
  writes to stdout.
- Layer splits start again (`cuda_archs_of` was missing).
- Setup offers contexts up to 256K, not 1M, for the own-path models.

### Build and CI
- The HIP, CUDA and CPU presets configure again: the CMake files named sources
  this fork does not have.
- The CUDA and Metal builds compile again. An RX 9070 (`gfx1201`) build no longer
  sets a batch window that the headers refuse to compile.
- Tests, docs checks and the settings register match the code; no test was
  skipped or disabled.

### Known limits
- Qwen4 with several requests at once: the response often leaves out the decode
  speed of a stream (`predicted_per_second` is null). The text is complete.
- Qwen4 and Qwen3.8-Flash-Next: with several requests running at once, a chat
  with pictures is read again each turn. One request at a time keeps its cache.
## v0.7.7 — Elastic K/V floor retry + KV streaming production config — 2026-12-12

Release [`v0.7.7`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.7).
Source: `main` on top of v0.7.6. One file changed (`engine/src/program/generate.cpp`),
plus the README Results refresh below. Normal requests are bit-identical; the retry
path only runs after a grow has already failed.

### The failure (found by `bench_protocol.py` at 250K)
On the 16 GB production host the 250K prefill cell failed: the elastic K/V
grew expert-cache slots down to the cache floor (128 slots kept), then
fresh-VRAM chunks, and still ran out ~17-32 chunks (34-64 MiB) short of
253,952 cells. The engine exited and the server reported unloaded until
restarted. The design intent - a request inside `--max-context` always
fits, the cache simply holding fewer experts while it is live - was broken
at the floor: the last 128 slots were never offered, and the grow's
rounded-up target (whole 8192-cell steps) wasted the tail.

### Changes
- **fix(engine)**: `kvg_ensure_pools` now factors the slot give-up into
  `evict_for_need(floor_limit, top_limit, safe_top, need_chunks)`. The
  first attempt is unchanged (floor 128, loan-region top, need rounded to
  the step target). If the grow still fails with the cache at its floor,
  the request is retried once: the floor slots are given up too, the need
  is recomputed against the cells already reached, and the grow targets
  the exact request size (256-cell rounding) instead of re-asking for the
  rounded-up step. The retry never unmaps a chunk a live slot still
  shares (guarded sweep), so no prompt-path buffer can fault.
- **docs**: README Results replaced with a fresh `bench_protocol.py` run
  on the production configuration (262144 ctx, batch 4, v0.7.7 engine,
  2026-12-12): prefill 3,247.5 tok/s @2K rising to 5,042.5 @128K, decode
  96.6/132.1/110.2/138.5/108.4 tok/s (prose/fib/json/code/repeat), agent
  suite 8/8. The 250K cell is documented as refused on this card.

Production also switches the K/V path from `--kv-grow` to
`--kv-resident 32768` (host config only, no engine change): unlike the
elastic K/V, which is VRAM-only by construction (`--kv-grow` requires
`--kv-resident` off), KV streaming keeps 32,768 cells per QSA layer in
VRAM and the full 262144-cell K/V in 1.41 GiB of pinned host RAM. On the
16 GB card the elastic path still comes up ~31 chunks (62 MiB) short at
250K - a hard capacity limit, measured with the cache at its floor and
with `--vram-reserve-mib` lowered to 512 (4,463 -> 5,105 slots does not
change the total). Streaming runs the whole ladder; decode moves within
run-to-run noise (see benchmark below).
### Verified
- Isolated 250K-token request against the patched build (production
  config, cold start): still ~31 chunks (62 MiB) short - a hard capacity
  limit of 16 GB with a 4,463-slot expert cache, not a code path. Lowering
  `--vram-reserve-mib` to 512 grows the cache to 5,105 slots and does not
  change the total, so the gap stays. The request now returns HTTP 400
  (`the K/V cannot grow to this prompt: no VRAM is left`) and the engine
  stays loaded - no restart, no `loaded: false` window.
- `bench_protocol.py` full run on production with the streaming config
  (v0.7.7 engine, `--kv-resident 32768`): prefill
  3075.8/4616.8/4915.3/5253.2/5171.0/5276.8/5065.1/4484.1 tok/s at
  2K/4K/8K/16K/32K/64K/128K/250K, decode
  91.0/121.2/128.1/145.6/98.2 tok/s (prose/fib/json/code/repeat), agent
  8/8 at 78.7-123.9 tok/s. Expert cache 4,267 slots (6.64 GiB); KV in
  1.41 GiB pinned RAM. The full 262144 context is servable.
- Production smoke after install: health ok, `loaded: true`, short
  completion at 90.7 tok/s predicted.
## v0.7.6 — Native 1M Context Fix (trained length from GGUF) — 2026-12-12

Release [`v0.7.6`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.6).
Source: `main` on top of v0.7.5. Bug fix only — vector behavior unchanged for
existing 262144 runs (type none is the identity rotation either way).

### The bug
Qwen4-35B-A3B is a native 1M model: its GGUF declares
`qwen4exp.context_length = 1048576` with NO `rope.scaling.*` keys, so no
YaRN is needed at 512K or 1M. Strata nonetheless hardcoded the trained
length as 262144 in two places:

- `engine/src/program/generate.cpp`: `RopeScaling::orig_ctx` defaulted to
  262144 and only a `rope.scaling.original_context_length` key could move
  it - a file that names none (this one) always read as "trained 262144",
  so any `--max-context` past that printed a false past-trained warning
  and pointed at YaRN as the fix.
- `terminal/setup.py`: `derived_factor` / `resolve_rope` defaulted
  `trained=262144`, so setup automatically attached `--rope-scaling yarn`
  (factor 2 at 512K) to every context past 256K - actively wrong for a
  native-1M model - and refused an explicit `--rope-scaling none` there.

### Changes
- **fix(engine)**: when the model file names no `rope.scaling.*` keys,
  `orig_ctx` falls back to the file's own `<arch>.context_length`
  (1048576 here). Precedence is unchanged otherwise:
  `--yarn-orig-ctx` > `rope.scaling.original_context_length` >
  `context_length` > struct default. The past-trained warning now fires
  only past the model's real length.
- **fix(setup)**: `trained` defaults to 1048576 and the context menu gains
  1M; 512K setup runs now resolve to (None, None) - no scaling flags -
  instead of auto-yarn. `resolve_rope` messages name the actual trained
  length.

### Verified
- `terminal/tools/test_setup_rope.py`: 19 tests pass (rewritten for the
  native-1M defaults: 512K/1M add nothing, past-1M still refuses none).
- Engine at `--max-context 524288`, no rope flags (patched build):
  exit 0, no past-trained warning, no scaling active - the 512K run is
  plain native angles. Production (262144) unchanged.

## v0.7.5 — README Benchmark Refresh + bench_protocol.py — 2026-12-12

Release [`v0.7.5`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.5).
Source: `main` on top of v0.7.4 (fair admission + slot drafts off preserved;
engine binary still v0.7.3). Documentation/tooling only — no behavior change.

### Changes
- **docs**: README Results block re-measured with `bench_protocol.py`
  (prefill ladder + decode scenarios, cold KV) on the production server
  (262144 ctx, `STRATA_BATCH_KV_GROW=1`, `STRATA_ADMIT_FAIR=1`,
  `STRATA_BATCH_DF2=0`, VRAM 1380 MHz): prefill 3,155–5,166 tok/s,
  decode short/prose/code/json 83.8/89.1/120.6/111.1 tok/s.
- **tools**: `bench_protocol.py` added to the repo (was only on the
  production host): the prefill ladder (2K–250K, NONCE, `reasoning_effort=off`),
  the five decode scenarios and the 8-task agent suite, with
  `timings.*_per_second` read with a wall-clock fallback.

## v0.7.4 — Fair Admission (STRATA_ADMIT_FAIR) + Slot Drafts Off — 2026-12-12

Release [`v0.7.4`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.4).
Source: `main` on top of v0.7.3 (batch slots elastic preserved). Serve-layer
change only — the engine binary is unchanged (v0.7.3, `strata-v0.7.3-bkvg`).
Production on RX 9070 (gfx1201) runs with `STRATA_ADMIT_FAIR=1`,
`STRATA_ADMIT_MAX_WAITING=32` (systemd `Environment=`, the server reads these
at import) and `STRATA_BATCH_DF2=0` (engine env in the config).

### Changes
- **feat(serve)**: mbufo-style fair admission (`STRATA_ADMIT_FAIR=1`,
  ported from `dardeaw/strata-nvfp4-volta` v0.7.4/v0.7.5 `cd850c8cce` /
  `1a0f0d28e2`): per-client round-robin over the control-line queue
  (last-admitted client rotates to the back; `X-Client-Id` header, else
  source IP), with `STRATA_ADMIT_SHORT_FIRST` applying inside a bucket,
  due-decoder priority (a decoding continuation goes before a fresh
  arrival, `_due_waiting`), a bounded queue (`STRATA_ADMIT_MAX_WAITING`,
  over-limit requests get an immediate 503), and the matching slot-claim
  gate (`_slot_claim_ok`: only the rotation leader's waiters may claim a
  free slot). Default off = previous FIFO.
- **ops**: slot DFlash2 drafts (`STRATA_BATCH_DF2`, on by default when
  `--draft dflash2` meets `--batch`) measured as a net loss on the 16 GB
  tiered card and turned off in production: every batch window carried
  each slot's token plus spare-row drafts, acceptance did not cover the
  longer windows, while the solo path is unchanged. Set
  `STRATA_BATCH_DF2=1` to force them back on.

### Measured on RX 9070 (interleaved arms, fresh restart per arm)
| arm | c4 prose | c4 struct | c1 prose | c1 struct |
|---|---|---|---|---|
| slot drafts on (v0.7.3 prod) | 138–140 | 132–133 | 89–90 | 117–119 |
| `STRATA_BATCH_DF2=0` | 163–165 | 157–158 | 87–91 | 113–119 |

Window shape: drafts on = 4.2–6.3 rows, 26.9–42.6 ms/window (emit
2.3–8.0 ms); drafts off = 3.9 rows, 21.6–22.9 ms/window (emit 0 ms).
Flood fairness (8-inflight flooder vs short victim): victim TTFT
~1.6 s mean off → ~0.3 s in 3 of 4 trials on; aggregate throughput
unchanged within noise. ITL now: solo 13.3 ms median, c2 14.9 ms,
c4 20.8 ms per stream.

## v0.7.3 — Batch Slots Go Elastic (STRATA_BATCH_KV_GROW) — 2026-12-12

Release [`v0.7.3`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.3).
Source: `main` on top of v0.7.2 (repeated-history dedup and MAX_T=32 preserved).
Engine change is opt-in (`STRATA_BATCH_KV_GROW=1`, default off = bit-identical
pre-allocation); production on RX 9070 (gfx1201) runs it with the switch on.

### The regression this fixes
At `--max-context 262144` with `--batch 4`, each slot session pre-allocated its
full K/V (1.85 GiB): 7.41 GiB of the 16 GB card went to four slot K/Vs written
for contexts the requests never reach, leaving the expert cache 352 slots
(0.55 GiB) and routed shares of VRAM 7% / PCIe 52% / CPU 41%. The v0.7.0 sealed
numbers (c4 prose ~150 tok/s, ~23 ms/window, 97%+ cache share) were measured
at 64K context (4,492 slots); at 262K the same binary measured c4 prose
~107 tok/s. Three-way A/B on one config (sealed v0.7.1 binary vs v0.7.2 binary
vs a from-source rebuild) showed the binaries within noise of each other: the
loss was the context-size/VRAM split, not the v0.7.2 engine changes.

### Changes
- **feat(engine)**: `--kv-grow` now also applies to `--batch` on one GPU when
  `STRATA_BATCH_KV_GROW=1` (was hard-refused with batch: `o.batch == 0`).
  Slot sessions carve their init cells only, pool growth happens per slot
  before admission copies and before any window past the mapped cells
  (`kvg_ensure_pools` / `slot_kv_grow_to`), and slot QSA states borrow the
  main session RoPE table (`session_bytes_elastic` / `session_init_elastic`).
  Expert-cache giving/trimming is shared with the main session; trim only
  ever shrinks main-session pools. Default off keeps the previous
  pre-allocation path byte-identical.
- **fix(engine)**: `session_init_elastic` releases slot-owned RoPE copies
  before re-pointing (no leak, no double-free; the release only unregisters).
- Production config: `STRATA_BATCH_KV_GROW=1` added; context stays 262144.

### Measured on RX 9070 (fresh restart per arm, interleaved arms)
| arm | c4 prose | c4 struct | c1 prose | expert slots |
|---|---|---|---|---|
| v0.7.3, switch off (default) | 105–109 | 104–112 | 73–74 | 352 |
| v0.7.3, `STRATA_BATCH_KV_GROW=1` | 133–141 | 130–134 | 90–94 | 4,332 |

At 262144 context with the switch on: batch windows ~26.7 ms (4.2 rows) /
~41.6 ms (6.2 rows), routed VRAM 90–94% / PCIe 3–5% / CPU 3–5%, c1 struct
~129 tok/s — the sealed-build operating point, at the full context.
Prefill (16K tokens, `STRATA_PREFILL_TIMING=1`): 4,690 tok/s.
Wave 0 cost tables: `~/wave0_20261212/` on the production host (not in-tree).

### Deployment note
- Binary `strata-v0.7.3-bkvg` (md5 `b084b05dcae528491d789a513681c1c3`) built
  from this tag in `build-hip/` (`-DSTRATA_GEOMETRY=q4_lite`, gfx1201,
  `STRATA_WINDOW_MAX_T=auto`); `strata-prod-bin/current` points at it.
  Rollback: point `current` back at `strata-v0.7.2` and restart the unit
  (the v0.7.3 binary ignores the switch when unset).


## v0.7.2 — Repeated-History Dedup & MAX_T=32 Source Preservation — 2026-12-11

Release [`v0.7.2`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.2).
Source: `main` at `8a2c51a43` plus this changelog commit; serve-layer dedup
running in production on RX 9070 (gfx1201, Nobara) via
`strata-qwen4-35b.service` (drop-in `zz-h23.conf`, exp-adapt-v2.json).
Engine binary unchanged (sealed `bin-p1b-base`); its MAX_T=32 patches are
now in-tree (below), so the sealed binary is reproducible from this tag.

### Changes since v0.7.1
- `bb9d33bf4` **feat(serve)**: repeated-history washing in `encode_prompt`
  (`serve/history_dedup.py`, toggle `STRATA_DEDUP_REPEATED_HISTORY=0`):
  consecutive identical tool call+result units — and verbatim two-step
  A-B-A-B cycles — collapse to the first occurrence plus a count note,
  breaking cross-turn repetition loops that sampling penalties cannot reach
  (presence penalty only counts tokens generated in the current reply).
  Signatures ignore per-call ids, argument key order, `description`
  labels, and trailing whitespace; system/developer turns and image
  messages never collapse, and a run reaching the end of the history keeps
  its last unit/cycle. Measured on the production service: a 100-repeat
  looping history drops from 5386 to 269 prompt tokens, while a legitimate
  polling history with changing results is untouched (457 = 457).
- `77b041da0` **feat(engine)**: `STRATA_WINDOW_MAX_T=32` is now a supported
  verify-window size (validation in `window_limits.hpp` / CMake, 32-wide
  kernels in `iq_kernels.cu` / `verify_kernels.cu`). These are the sealed
  production (`stable-c4-146-every8`) capability patches, preserved into
  the tree from the kvpool build checkout where they previously existed
  only as uncommitted changes.
- `d5b65af79` **test(serve)**: adversarial dedup coverage (false-positive
  guards, scale run, render-level pairing check) in
  `serve/test_history_dedup.py`.
- `8a2c51a43` **docs**: `docs/AGENT_CLIENTS.md` — configuring agent clients
  (OpenCode/DSH/generic): thinking controls, model-card sampling presets,
  repeated-history washing, and loop-safe settings; linked from README and
  `docs/AI_SETUP.md` §6.
- CI/test fixes merged since v0.7.1 (range `8fcb9c127`..`d296edf00` on main).

### Deployment note
- `main` is now the fork's default and only production branch. The former
  default `mxfp4-rdna` (v0.6.0 line, carrying the gfx11 commits) is archived
  at `archive/mxfp4-rdna-v0.6`; nothing is deleted.
- Production on the RX 9070 host runs this tag from the single
  `strata-q4lite-rdna` checkout; rollback is checkout of the previous tag
  plus a service restart. Engine binary is unchanged by this release.


## v0.7.1 — Serve Reasoning Metadata & Qwen4 Effort Remap — 2026-12-10

Release [`v0.7.1`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.1).
Source: sealed production engine (`a1f16e8f1`, `stable-c4-146-every8`) plus serve-layer changes;
running on RX 9070 (gfx1201) via `strata-qwen4-35b.service` (drop-in `zz-sealed.conf`, exp-adapt-v2.json).

### Changes since v0.7.0
- `845eb7a4c` **feat(serve)**: `/v1/models` now exposes per-model reasoning capability in two shapes —
  the rich native `reasoning` object (support/can_disable/can_select_effort/efforts/default/budget) and the
  models.dev-standard `reasoning_options` array (`[{type:"effort",values:[none,low,high,xhigh]},
  {type:"budget_tokens",min:1,max:1024}]`) — so OpenAI-compatible clients can build correct per-model
  effort menus without a provider table. Qwen4: efforts low/high/xhigh, budget 1..1024 (config
  `reasoning_budget_tokens`), default off (`reasoning_effort: none` in exp-adapt-v2.json).
- `0c8c165a8` **fix(qwen4)**: client effort word `high` now maps to template `xhigh` (`EFFORT` map),
  so TUI Low/Medium/High collapse to three distinct levels (low/high/xhigh) instead of duplicating;
  the Qwen4 template rejects `medium`/`max` anyway.

### Deployment note
- systemd unit now runs the sealed config via drop-in `/etc/systemd/system/strata-qwen4-35b.service.d/zz-sealed.conf`
  (ExecStart -> exp-adapt-v2.json); service enabled for boot persistence. The previous manual orphan
  process on :8081 was replaced by the unit.

## v0.7.0 — Qwen4-35B-A3B MXFP4 Sealed Production (stable-20261209-2) — 2026-12-10

Release [`v0.7.0`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.0).
Source: `a1f16e8f1` on branch `exp/qsa-dynamic` — the sealed production build
(`stable-c4-146-every8`) running on RX 9070 (gfx1201, 16 GB), Core Ultra 7 265H.

### Sealed configuration (exp-adapt-v2.json)
- Model: Qwen4-35B-A3B-MXFP4_MOE + DFlash2 draft (`--spec 7 --spec-min-p 0.5 --draft-conf 0.5 --batch 4`)
- Adaptive expert cache: `--adapt-every 8 --adapt-decay 0.85 --adapt-swaps 256 --adapt-async 1`
- Draft skip: `STRATA_DRAFT_ADAPT_SKIP=1`, `STRATA_DRAFT_SKIP_ACC=0.35`
- Balancing: `STRATA_BALANCED_FILL=1` (baseline 96), `STRATA_BUS_DYN=1`, `STRATA_RANK_ACROSS=0`, `STRATA_COMMIT_ASYNC_BATCH=0`
- KV: `q4_0` + grow; prefill `auto:16384`; max-context 262144; VRAM reserve 1536 MiB

### Changes since v0.5.0
- `d785122df` perf(cpu): MXFP4 multi-token dot for CPU expert rows (opt-in `STRATA_MXFP4_MULTI=1`).
- `5b91a0803` WIP(hc): gfx12 spin-count barrier for the persistent HC read — not usable on gfx1201, kept as reference only.
- `86ae6a89b` perf(gpu): EXPDEC down kernel for MXFP4 (`n_ff=512`, opt-in `STRATA_EXPDEC_DOWN=1`); expdec_bench covers 39/39.
- `f6181e947` docs(expdec): MXFP4 gate/up is a float-order difference, not bit-identical.
- `2a7b75304` stable-20261209: BALANCED_FILL(96) + BUS_DYN + RANK_ACROSS=0 + COMMIT_SYNC=0; MXFP4 RDNA3 scale fix. c4 133 tok/s, c1p 94 tok/s.
- `a1f16e8f1` stable-20261209-2: DF2 per-slot adaptive skip (`STRATA_DRAFT_SKIP_ACC=0.35`). c4 135 tok/s, emit halved.

### Sealed benchmarks (fresh restart, RX 9070 gfx1201)
| scenario | tok/s (run 1 / run 2) |
|---|---|
| c4 prose | 149.97 / 139.32 |
| c4 struct | 154.69 / 155.05 |
| c1 prose | 94.39 / 94.85 |
| c1 struct | 130.23 / 129.19 |

Batch profile: avg ~4.1 rows, ~23 ms/window, cache hit 97.3–97.5%, commit ~1.8 ms, emit ~1.4–1.6 ms.

### Note on branch topology
`exp/qsa-dynamic` diverged from `main` / `mxfp4-rdna` at `ffa80d731` (2026-11-02).
It carries the q4_lite 0.1.75.1 port, RDNA3/RDNA4 prefill kernels, vision (v0.5.0 line)
and the 2026-12-09 stable tuning. `v0.6.0` remains on `mxfp4-rdna`; this tag marks the
sealed production line for Qwen4-35B-A3B MXFP4 on RX 9070.
