# Changelog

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
