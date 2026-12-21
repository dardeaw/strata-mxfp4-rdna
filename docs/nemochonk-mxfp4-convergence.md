# MXFP4 convergence: fork (Qwen4 q4_lite) vs upstream NemoChonk (ncx)

Static comparison of the two MXFP4 implementations in this tree, and the
share-out plan. Written before any code was unified; benchmark numbers on the
RDNA4 host (RX 9070, gfx1201) decide the dispatch choices marked TBD.

## The two implementations

### Fork (production, `engine/src/kernels/cuda/iq_kernels.cu` + prefill)

ggml-style `block_mxfp4` (32 nibbles + one e8m0 byte), specialized hand-tuned
paths:

| Piece | Where | Notes |
|---|---|---|
| `vec_dot_mxfp4_q8_1` | iq_kernels.cu:885 | W4A8 dot: MXFP4 weights x Q8_1 activations via dp4a; fixed float order `((e8m0 * d8) * sumi)` |
| `kvalues_mxfp4` + `get_int_from_table_16` | iq_kernels.cu | int16 e2m1 table (fork `kvalues_fp4` population fixed in eb234d489) |
| `ed_gu_mxfp4_rows` (EXPDEC gate/up) | iq_kernels.cu:2813 | 16-lane sub-warp, xor 8-4-2-1 reduction matching `vec_dot` order; float-order documented non-bit-identical to the separate-passes path (f6181e947) |
| EXPDEC down rows | iq_kernels.cu:3003 | down-projection MXFP4 rows at n_ff=512 |
| `dq_mxfp4` | iq_kernels.cu:3679 | plain dequant |
| Fused prefill `T_MXFP4` native_f16 | prefill/moe_fused_iq.cu | RDNA3 (gfx11) port d13d37264 + GU256 fix eb234d489 |
| RDNA3 scale fix | expert_source/verify/prefill (2a7b75304, sealed) | scale application-order correction found on hardware |
| CPU multi-token dot | `STRATA_MXFP4_MULTI` (d785122df) | batched CPU expert rows for verify windows |

### Upstream (NemoChonk `ncx`, `engine/src/nemochonk/ncx/ncx_codec.cuh` + `nc_kquant_kernels.cu`)

A generic "sb" (bitplane) codec dispatching on a quant `code` (MXFP4, S4/S3/S2,
E8P, ...), written for readability across formats:

| Piece | Where | Notes |
|---|---|---|
| `kE2M1[16]` + `e2m1_val` | ncx_codec.cuh:26 | float table decode |
| `ue8m0_f` | ncx_codec.cuh:24 | e8m0 scale to float (`255 -> 0`) |
| `sb_dec` / `mat_dec` | ncx_codec.cuh:55/84 | generic element decode by code |
| `sb_dot_x` (float act) / `sb_dot_q` (Q8 act) | ncx_codec.cuh:184/226 | generic dots |
| `sb_load1/2`, `sign_mask4`, `neg_bytes`, `e2m1x2_4` | ncx_codec.cuh | packed loads, sign tricks |
| INT8 grouped prefill | ncx_expert_grouped_i8.inc | activations quantized once -> INT8 tensor-core grouped experts; MXFP4 weights converted per tile |
| BW block-scaled experts | ncx_expert_bw*.inc | sm_120 path (off by default upstream) |
| CPU pool | `nc_cpu_mxfp4.cpp` + `ncx_cpu_expert*.cpp` (AVX2/AVX512/VNNI) | 3-stage hybrid pool, 0% idle |

Already shared before this work: `engine/src/quant/sk_codecs*` (S-quant
codecs + the AVX-512 MXFP4 dot added in the quant-layer commits) is used by
both engines; `engine/include/strata/hip_compat/` is the common HIP shim
(upstream additions `cuda_bf16.h`, cublas TENSOR_OP defines, runtime aliases
were backported to build on ROCm 7.2 — see the HIP build fixes on the branch).

## Semantic differences to settle (parity test decides)

1. **Scale application order**: fork `vec_dot_mxfp4_q8_1` multiplies
   `(e8m0_scale * d8) * sumi` with int16 table values; ncx `sb_dec` computes
   `e2m1_val(nib) * ue8m0_f(e)` in float. Results differ in last-ulp rounding
   and, per f6181e947, in accumulation order for gate/up. Neither is "wrong";
   the fork order is the production-sealed one on RDNA3/4 Qwen — convergence
   keeps it as the reference and measures ncx decode against it.
2. **e8m0 edge cases**: ncx maps exponent 255 -> 0.0; fork table path treats
   the byte as a plain power-of-two scale. Real checkpoints should not carry
   255, but the parity harness must include it.
3. **Sign handling**: ncx `sign_mask4`/`neg_bytes` XOR-subtract trick vs fork
   sign-extended table entries — verify -0 / smallest-subnormal rows.

## Share-out plan

1. **Parity harness first** (CPU, no GPU): feed identical MXFP4 blocks
   (including 255-scale and subnormal rows) through fork `dq_mxfp4` semantics,
   ncx `sb_dec`, and an FP32 reference; record max ulp diff per element and
   per dot. Decide the canonical order from the data.
2. **Shared decode header**: extract the winning block-decode (e2m1 table +
   ue8m0 scale application) into `engine/include/strata/quant/mxfp4_decode.cuh`
   as a `__host__ __device__` inline used by both `iq_kernels.cu` and
   `ncx_codec.cuh`; keep each engine's kernel scheduling untouched.
3. **Dispatch by benchmark, on .67 (gfx1201)**:
   - Decode GEMV: fork `vec_dot_mxfp4_q8_1` path vs ncx `sb_dot_q` — pick per
     arch (wave32 RDNA favours fork's 16-lane rows; measure).
   - Prefill grouped experts: fork GU256 fused `T_MXFP4` vs ncx INT8 grouped —
     measure at chunk 256/1024/4096.
   - CPU experts: fork `STRATA_MXFP4_MULTI` batched dot vs ncx 3-stage pool
     (AVX2/AVX512-VNNI variants) — measure at 1 and multi-token verify.
   - EXPDEC down kernel: candidate to port into ncx decode if it wins on
     gfx1201 (it is the only piece with no upstream counterpart).
4. **Regression gate**: every shared-header change runs the fork Qwen4 sealed
   config (output parity spot-check + tok/s) and `nc_unit_test` before merge.

## Status (2026-12-21, RX 9070 gfx1201, ROCm 7.2)

- HIP build works (hip_compat backports + CMake HIP fixes + `observe` stub);
  `nc_unit_test` passes on gfx1201.
- **Prefill optimization results** (ncx, Compact pack, defaults only):
  - Baseline upstream HIP: pp4096 ~440 tok/s (nc) / ~520 (ncx).
  - `NCX_WMMA_GEMM=1` (now RDNA4 default): pp4096 1352 — the int8 WMMA trunk
    GEMM is 8.6x faster than dequant+rocBLAS here (g_in 0.494 -> 0.057 ms/tok),
    contrary to the Windows-era arch-table note.
  - Grouped-expert tile `NCX_GPC` 16 -> 48 (dynamic shared memory in w1/w2):
    pp4096 1943-2640, pp8192 2628, pp32768 2313 tok/s.
  - hipBLASLt tuned BF16 GEMM in `nc_bf16_linear` (exact-shape heuristic
    cache, fork `gemm.cu` pattern): engaged for DSA/GDP BF16 projections;
    neutral-to-positive on top of WMMA.
  - Remaining profile (pp4096): experts ~30% (x_prep+w1+w2), DSA 20%,
    GDP recurrence 17%, trunk GEMM 12%.
- UD-Q4_K_XL vs MXFP4_MOE GGUF on the nc engine: identical within noise
  (pp2048 ~440, tg ~55-59; MTP tg ~67-78 at 75% acceptance).
- gfx12 WMMA tiled MQA (HIP port of the CUDA-only tiled kernel): mixer_dsa
  0.086 -> 0.034 ms/token; pp4096 ~2540, pp32768 ~2735 tok/s. DSA sub-split:
  in-proj 1%, indexer 2%, attention itself is the rest.
- Fused WY gram+factor kernel (replaces SGEMM gram + factor launches;
  default on HIP, `NCX_WY_FUSE=0` disables): g_rec 0.073 -> 0.043 ms/token.
  RDNA4 arch default now `gdp_wy = true`.
- Trunk WMMA GEMM tile MT 64 -> 128 as two 64-token halves through static
  shared (dynamic-smem attribute silently fails on the templated kernel
  under ROCm 7.2 — launches drop; caught by serve token comparison):
  pp4096 2157-3109, pp8192 2960-3374, pp32768 2976-2983 tok/s across runs
  (clock-state variance is large; long-prompt sustained ≈ 3000).
- Still open for 3200: GDP recurrence chunking on HIP (WY SGEMM phases are
  launch-bound; recurrence ≈ WY measured), INT8 grouped experts on HIP
  (CUDA-only today), and host-sync overlap in the pool layer step.
