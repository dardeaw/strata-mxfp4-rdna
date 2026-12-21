# NemoChonk ncx — handover checklist

Last updated: 2026-12-21 (session stopped here by request).
Goal that was being pursued: **prefill ≥3000 tok/s and faster than Qwen3.8-Flash-Next**
(2580 tok/s @32K in the restored README Flash-Next section, v0.6.0 lines 99–137).
**Status: NOT met.** Best legitimate measurements below. Production is healthy and
correct; do not re-run the exhausted experiments listed at the end.

## 1. Current production state (.67, RX 9070 / gfx1201)

- Service: `nemochonk-serve` (systemd, enabled+active), port **8082**, API key `nemochonk67`.
- Engine: ncx binary via symlink `~/nemochonk-work/bin/strata-nemochonk` →
  `~/nemochonk-work/strata-mxfp4-rdna/build-nemochonk/ncx` (the `strata-nemochonk` basename
  matters: terminal serve enables the nemochonk slot/sampling paths only for that name).
- Run config: `~/nemochonk-work/strata-mxfp4-rdna/strata-nemochonk-compact.json`
  (exe = symlink above, model = `models/packs/NemoChonk-Nano-95B-A7B-Compact.strata`,
  `--ctx 131072 --vram-reserve-mib 1024`, arch `nemochonk`, model_name
  `nemochonk-nano-95b-a7b-preview`). The nc-engine (GGUF) config is preserved alongside as
  `strata-nemochonk-nc.json` for rollback.
- Unit file: `/etc/systemd/system/nemochonk-serve.service` (PP-on defaults; an
  `NCX_PP_CHUNK=0`/`NCX_TMAX=8192` variant was tested and reverted — do not re-enable
  without re-measuring protocol maps, it degraded decode).
- opencode (local Windows): provider `nemochonk67` → `http://192.168.68.67:8082/v1`,
  model `nemochonk-nano-95b-a7b-preview`. Config backup: `opencode.jsonc.bak-20261221-nemo67`.
- Verify: `systemctl is-active nemochonk-serve`, `curl http://192.168.68.67:8082/health`,
  then a chat + tool-call smoke (scripts in %TEMP% may be gone; use bench_protocol health).
- **Constraint from the user: do not touch .55 / its mbufo service.** Read-only checks only,
  and only if asked.

## 2. Numbers (all legitimate: kernels actually executing, outputs verified)

| Configuration | pp4096 | pp32768 | decode |
|---|---:|---:|---:|
| Production (protocol, warm pool) | 1887 | 1789 | ~50 tok/s |
| Production (protocol, cold pool) | 987 | 981 | ~50 tok/s |
| Direct bench, warm pool | ~1450–1640 | ~1909 | ~50 tok/s |
| Direct bench, PPoff+tmax8192 (experiment) | 1899 @8192 | **2041** | — |
| Flash Next bar (125B, README v0.6.0 §99–137) | 1162 @4K | **2580** | 59–99 tok/s |

Per-parameter parity: Flash 2580 × 95/125 ≈ 1960 tok/s for a 95B model — direct 2041 is
already at parity. 3000 would require ~53% better per-FLOP efficiency than Flash's fused
kernel.

## 3. Git state

- Repo: `dardeaw/strata-mxfp4-rdna`, branch `main` @ `df2cd3e1a` (clean tree at handover).
- PR #1 (merge of `feat/mistral5-nemochonk-nano`) merged; correction comments on the PR
  retract the original 3200 tok/s claim (it was measured with dead kernels, see §5).
- Tags: v0.7.9 (PR merge + indexer dispatch fix), v0.7.10 (ncx protocol numbers),
  v0.7.11 (warm-pool protocol numbers), v0.7.12 (act16). README Flash-Next section
  restored verbatim from v0.6.0 (`7c67151d1`) — do not remove it again.
- Local clone used for authoring: `%TEMP%\strata-mxfp4-rdna-work` (Windows TEMP, not the
  Default Project workspace). .67 work tree: `~/nemochonk-work/strata-mxfp4-rdna`
  (branch `main`, has pre-existing stashes `pre-prod-main-20261221` /
  `pre-prod-untracked-20261221` from the production cut-over — leave them).

## 4. What the production binary contains

- WMMA gfx12 indexer scores (dispatch fixed, see §5) + hist11 multi-row topk selection
  for ctx>8192 (validated vs brute force), det_topk path ≤8192 unchanged.
- Grouped f16 WMMA experts, 56 pairs/item, smem-staged pair-tiles, 512-thread blocks,
  packed MXFP4 nibble decode (`sb_decode8_frag`), act output in fp16 between W1/W2
  (`k_expert_act16`), register-prefetched activation staging.
- GDP recurrence on RDNA4 (`gdp_wy=false` in arch table; WY code paths remain for
  other archs, `NCX_FORCE_WY=1` forces for A/B).
- Mixed-batch serve slots (terminal serve), KV quant bf16/q8_0/q4_0 (nc engine side),
  serve checkpoint interval 32768 in ncx serve loop.
- Env-gated experiments (default OFF, measured neutral): `NCX_GRP_PERSIST=1`
  (persistent work-queue grouped kernels), `NCX_GRP_STAGE=1` / `_W1` / `_W2`
  (smem weight-staged kernels), `NCX_NO_WMMA_IDX` (vec indexer fallback),
  `NCX_NO_HIST11`, `NCX_NO_WY`, `NCX_WY_FUSE=0`, `NCX_W2_SPLITK` was **removed**
  (partials OOM at chunk 4096 — do not resurrect without a bounded partials design).

## 5. Bugs found & fixed (silent-launch / correctness)

1. **WMMA indexer never dispatched**: dispatch was `#if defined(__GFX12__)` in a host
   function; `__GFX12__` is device-pass only → always compiled out, vec scorer always ran.
   Fixed by removing the guard (runtime sm≥120 gate). The never-run kernel also had two
   indexing bugs (smK staging used warp-dependent `pos0`; epilogue double-counted the
   pos-half offset), both fixed and validated (unit test mismatch=0, brute-force PASS,
   serve A/B identical).
2. **Fused WY gram+factor**: dynamic smem 66048B+static > gfx1201 65536B opt-in →
   launch silently failed (zero gram). Also computed transposed gram (qk⁺·qk instead of
   qk·qk⁺). Fixed (smem overlay qt/sg, opt-in gate, launch-error fallback, swizzled
   accumulation with correct semantics). Still **slow on HIP** (41ms/launch, §7) —
   RDNA4 therefore uses recurrence; WY-FUSE=0 SGEMM path ≈ recurrence speed.
3. **HIP grouped experts**: at NCX_GPC=56 smem asks 87/116KiB (>65536B opt-in) → launches
   silently failed; kernels also only computed first 16 pairs/item. Fixed by 16-pair cap
   (e5f84b4cc), then restored 56-pair reuse via register pair-tiles with global/smem
   activations (341e1055b, c2e046743). CUDA grouped kernels share the 16-row structure —
   **latent same bug on CUDA for items >16 pairs, not fixed (no CUDA device to validate)**.
4. **Warp-collective skip bug** (in the first 56-pair rewrite): per-lane `if (arow<cnt)`
   around WMMA corrupts hh-mapped rows; fixed by zero-filling fragments and always
   executing WMMA.
5. **Elastic KV plan/runtime mismatch**: plan excluded KV state whenever the env var was
   set, but ROCm VMM is unavailable here → fallback plain allocation with pool already
   enlarged (unsafe at long ctx). Fixed: exclude only when VMM actually engages
   (`df2cd3e1a`). Note `NCX_ELASTIC_KV` gives no benefit on this ROCm.
6. **Split-K W2 partials alloc bug** (found & reverted): cap was committed before malloc;
   a failed alloc left cap large + null ptr → next call launched with null partials
   (page fault). Code removed; do not resurrect without bounded partials.

## 6. Diagnostics conclusions (do not redo)

Component-removal experiments on the grouped path (total forward speed): remove fetch
+22%, remove WMMA +15%, remove activation staging +16%, remove slab loads+decode +8%.
Sum of parts > grouped share → latency chains overlap; no single lever >22%.
Perfect-kernel ceiling (all components free, impossible) ≈ 2600 tok/s < 3000.

Profile at pp32768 (correct config, NCX_PROF): x_w2 26%, g_rec 16%, x_w1 16–22%,
g_in 10%, mixer_dsa 7%, ffn_moe_rest 6%, x_prep 4%, g_conv 4%, router 3%, rest <2% each.
Direct bench is ~96% GPU-busy (not host-bound); clocks 2544MHz/207W not throttling
(perflevel high: +7% clock, 0% speed).

## 7. Experiments measured neutral or worse (do not repeat)

Item size 16/56/112 · block 128/256/512 threads · launch bounds (256,1/2/3) ·
unroll on/off · smem weight staging · double-buffered weight staging ·
register-prefetch staging · persistent work-queue · packed nibble decode ·
act fp16 (neutral-positive, kept) · dp4a int8 W1 (slower 1583 + wrong output, §8) ·
split-K W2 (partials OOM) · PP chunk 2048/4096/8192/off · tmax 4096/8192 ·
ctx 32768/65536/131072 · reserve 256/384/1024 · PP_STAGE 0/256 · POOL_HEAT on/off ·
PF early · WY fuse on/off × seq v1/v2/0 · DMTP5 (prefill 432 tok/s — mtp_live disables
pp chunk; decode unchanged 47) · perflevel high · elastic KV (unavailable → fallback).

## 8. Known broken / latent items (starting points if resumed)

- **int8 W1 dp4a path produces wrong output** (`NCX_I8_W1=1` → off-topic text).
  Static analysis found the logic consistent with the CUDA original (balanced hi/lo
  split, signed planes); suspect zq prep layout, FWHT var selection, or sudot4 operand
  packing. No unit coverage exists — write a synthetic comparison test
  (i8 vs f16 W1 on fixed tab/slab) before touching it. Even if fixed it measured
  slower (1583 vs 1909), so deprioritized.
- **WY fused gramfactor is pathological on HIP** (41ms/launch for 48 blocks;
  SGEMM path ≈ recurrence). Root cause not identified (spill/latency in invert phases
  suspected; `(256,1)` launch-bounds change makes it abort instead). Only worth
  revisiting if recurrence becomes the bottleneck after grouped speeds up.
- **CUDA grouped kernels** have the same >16-pair truncation latent bug (§5.3).
- **ncx has no Qwen-style `--kv-resident` streaming**; KV at ctx131072 costs 1.28GiB
  state in plan. A resident-cap + pinned-host overflow port is a substantial feature
  (est. +3–5% via larger pool), not the 3000 lever.
- **DMTP5 decode**: enabling `--dmtp5` in serve config drops prefill to ~430 tok/s
  (mtp_live forces tmax chunks). Fix would need pp-chunk interaction work in
  `ncx_serve.inc` (mtp_kv_only per chunk already exists).

## 9. Remaining work options (ranked by expected value)

1. **Flash-style fused kernel port** (the only path with theoretical headroom):
   persistent blocks already exist env-gated; missing pieces are (a) weight tiles
   decoded once per expert kept in smem/registers across its pair-groups (acc register
   pressure is the limiter — 112-pair test was slower), (b) async double-buffered
   staging via HIP async-copy intrinsics (not yet attempted), (c) int8 sudot4 for W2
   (needs §8 first). Multi-day effort; diag-bounded ceiling ~2600 tok/s — **does not
   reach 3000 even if perfect**. Only start if the goal is revised to ~2600 or
   relative-to-Flash parity+margin.
2. **KV-resident streaming port** (Qwen-style): +3–5% expected via larger expert pool.
3. **Accept current production** (~1900 direct / 1700–1887 protocol warm, decode ~50):
   already at per-parameter parity with Flash Next (2041 direct best vs 1960 parity).

## 10. Ops cheat sheet

- SSH (only way): `python "C:\Users\馮\.config\opencode\run_ssh.py" 192.168.68.67 "<cmd>"`
  (.55 is **off-limits** except read-only checks the user asks for).
- Build on .67: `cd ~/nemochonk-work/strata-mxfp4-rdna && ninja -C build-nemochonk -j 16 ncx nc_unit_test`
  (edit locally in %TEMP% clone → `--upload` changed files → build → test).
- Direct bench: `./ncx bench --model ~/nemochonk-work/models/packs/NemoChonk-Nano-95B-A7B-Compact.strata
  --prompts ~/nemochonk-work/prompts.json --ids 4096,32768 --gen 1 --ctx 131072`
  (stop `nemochonk-serve` first — VRAM).
- Protocol: `BENCH_BASE=http://127.0.0.1:8082 BENCH_KEY=nemochonk67 BENCH_OUT=<dir>
  python3 ~/nemochonk-work/bench_protocol.py` (repo copy in `tools/`, env-overridable).
- Unit tests: `./nc_unit_test` in build dir (62 checks, all pass at handover).
- Models on .67: Compact pack in `models/packs/`, DMTP5 pack alongside, UD-Q4_K_XL +
  MXFP4_MOE GGUFs under `models/UD-Q4_K_XL-GGUF/`, `models/MXFP4_MOE-GGUF/`;
  tokenizer dir `~/nemochonk-work/tok-nemochonk`.
- NAS (.68) downloads: `/share/ZFS18_DATA/Dardeaw-disk1/AI_Model/NemoChonk-Nano-95B-A7B-Preview-GGUF`
  and `...-MXFP4_MOE-GGUF`.
- Correctness smoke after any kernel change: direct ncx serve tool-call test
  (system+tools prompt must emit `[TOOL_CALLS]tools:read_file[...]`) + `nc_unit_test`.
  Bench speed alone is **not** evidence (three silent-launch bugs faked 3400 tok/s once).
