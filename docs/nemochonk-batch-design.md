# NemoChonk mixed-batch + KV quantization (fork convergence)

Goal: bring the fork's production serving properties to the NemoChonk engine —
engine-level mixed batch (multiple request slots) and KV-cache quantization —
instead of running upstream's single-sequence engine in parallel with the fork's
Qwen4/MXFP4 path. MXFP4 handling converges the same way: fork-proven RDNA
semantics (scale fix, GU256 fused prefill, EXPDEC, CPU multi-token dot) vs
upstream `ncx` (INT8 grouped prefill, 3-stage CPU pool) are benchmarked per
scenario on the target RDNA4 host and dispatched, with shared decode extracted
to `engine/include/strata/quant/` once parity is proven.

## KV quantization (already upstream, needs wiring + validation)

`strata-nemochonk --kv bf16|q8_0|q4_0` quantizes the DSA K/V cache (block-32).
Todo: validate on HIP gfx1201 (parity vs bf16, VRAM saved, tok/s), then expose
in `terminal/serve/nemochonk_kind.py` engine_args (cfg `kv` key) and the fit
planner default (q8_0 when VRAM-tight).

## Mixed batch Phase 1 (implemented)

Engine-level request slots, request-granularity switching:

- `--batch N` (default 1 = upstream behaviour unchanged). Per-slot context is a
  static partition `max_ctx / N` (256-aligned); each slot owns its GDP conv/ssm
  state, DSA K/V + indexer caches, MTP cache/pos, prefix checkpoints +
  `NcPrefixKvTracker`, suffix drafter, `cur_pos` and token history.
- `NcEngine::select_slot()` swaps the Impl vectors/pointers with the slot record
  (O(1) pointer exchange) between requests. Serve protocol: `GEN ... slot=<id>`
  key=val; INFO line reports `slots=N`; READY reports the per-slot context.
- Phase 1 limits: single GPU, `--elastic` off (static partition; the elastic
  VMM registry holds `DsaCache*` into the active vectors, which slot swapping
  would invalidate — per-slot VMM ranges are Phase 2).

## Mixed batch Phase 2 (todo)

- True interleaved scheduling: mix verify windows from several slots in one
  forward (the fork Qwen engine's window scheduler), instead of completing one
  request per slot switch. Needs per-slot GDP/MTP rollback histories to be
  switch-safe mid-generation (today switching is only safe between requests).
- Elastic per-slot KV: VMM ranges per slot growing from `--kv-init`, expert
  borrowing accounted per slot (port the fork's `STRATA_BATCH_KV_GROW`
  session-elastic policy).
- Multi-GPU / peer slots: allocate slot state on each block's owning GPU
  (pipeline) instead of the Phase 1 single-GPU restriction.
- Serve side: slot assignment + fair admission in `server.py` for the
  nemochonk family (the fork's `STRATA_ADMIT_FAIR` path is Qwen-only today),
  and `nemochonk_kind` passing `--batch` from the run config.
- Regression guard: fork Qwen4 sealed config output/speed must be unchanged
  by every shared-layer change (spec/hyp_compat/quant headers).
