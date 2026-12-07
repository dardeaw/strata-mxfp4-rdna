# Strata MXFP4 RDNA — Qwen4-35B-A3B (`v0.4.0`)

Branch of `strata-mxfp4-rdna` (`qwen4-35b-a3b`) rebased onto upstream **Strata `0.1.75.1`** (`STRATA_GEOMETRY=q4_lite`) with **Qwen4-35B-A3B-MXFP4_MOE** (`N=2048, HC=4, D=8192, LR=256, K=8, NE=256, n_ff=512, HV=32`, 16:2 GQA) + **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) optimizations for **AMD RDNA4 (`gfx1201`)** and **RDNA3 (`gfx11`)**.

## Key Changes (`v0.4.0` / engine `0.1.75.1` `q4_lite`)

- **Upstream `0.1.75.1` + `q4_lite` Geometry**: Native `q4_lite` geometry (`engine/include/strata/core/geometries/q4_lite.hpp`) with `.attn_qkv_gate.weight` split handling in `engine/src/core/native_dense.cpp`.
- **Prefill — RDNA4 & RDNA3 `MXFP4` + `hipBLASLt` + `q4_0` WMMA**:
  - Ported `T_MXFP4` (`type 39`) fused prefill kernels in `engine/src/prefill/moe_fused_iq.cu` for RDNA4 (`native_w11_kernel`) and RDNA3 (`native_h11p_kernel` / `native_f16_kernel`), including `kvalues_fp4` table initialization and `GU256` exclusion for `T_MXFP4`.
  - Enabled `hipBLASLt` top-4 heuristic auto-tune in `engine/src/prefill/gemm.cu` with token-range bucketing (`0f088c2ec`) so chunked prompts avoid per-chunk re-tuning.
  - Ported RDNA4 `q4_0` WMMA prompt attention (`145aba19e`) in `engine/src/kernels/cuda/qsa_prompt_attn.cu`.
- **Decode — `MXFP4` + `DFlash2` + `2048` Unroll**:
  - Ported `MXFP4` (`type 39`) `vec_dot_mxfp4_q8_1`, `Split<39>`, `EdGrid<39>`, `ed_gu_mxfp4_rows`, and `dq_mxfp4` in `engine/src/kernels/cuda/iq_kernels.cu`.
  - Added `N=2048` `STRATA_SMALL_UNR` fast paths in `engine/src/kernels/cuda/native_bf16.cu` and `engine/src/kernels/cuda/verify_kernels.cu`.
  - Updated `DFlash2` drafter (`engine/src/core/dflash2.cpp`, `engine/src/kernels/cuda/dflash2.cu`) for `N=2048, NH=16, NKV=2`.

## Results — RX 9070 16 GB (`gfx1201`, Nobara Linux)

Measured with `bench_qwen4.py qwen4-35b --quick` (`--kv q4_0`, `--max-context 131072`, `--spec 7 --draft dflash2`, `LimitMEMLOCK=infinity`, `STRATA_HC_Q8=1`, `STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_MXFP4=1`, `STRATA_EXPDEC=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `--adapt-async 1`):

| Prefill Length | Speed | Wall |
|---:|---:|---:|
| 2K | **1,837.4 tok/s** | — |
| 4K | **4,085.6 tok/s** | — |
| 8K | **4,719.7 tok/s** | — |
| 16K | **5,051.5 tok/s** | — |
| 32K | **4,961.6 tok/s** | — |
| 65K | **5,074.5 tok/s** | 10.5 s |
| 131K | **5,037.6 tok/s** | 20.9 s |

| Decode Scenario | Speed |
|---|---:|
| `short` | **66.70 tok/s** |
| `prose` | **79.70 tok/s** |
| `code` | **99.40 tok/s** |
| `json` | **76.70 tok/s** |

## Quick Build & Run

```bash
# RDNA4 (e.g. RX 9070 / R9700, gfx1201)
cmake -S engine -B build-hip -G Ninja \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j$(nproc) --target strata

# RDNA3 (e.g. RX 7800 XT / 7900 XTX, gfx1100;gfx1101;gfx1102)
cmake -S engine -B build-hip -G Ninja \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1101;gfx1102"
cmake --build build-hip -j$(nproc) --target strata

PYTHONPATH=terminal python3 -m serve.server --engine strata --config strata-q4lite-rdna.json --port 8081 --host 0.0.0.0
```
## RDNA3 (`gfx11`) Notes — Qwen4-35B-A3B (`v0.4.0`)

- **Required Environment Switches on Discrete RDNA3 (`gfx1100` / `gfx1101` / `gfx1102`, e.g. RX 7800 XT)**:
  - `STRATA_PF_F16=1` + `STRATA_PF_FUSED_MXFP4=1`: enables `native_f16_kernel<T_MXFP4>` / `native_h11p_kernel<T_MXFP4>` FP16 matrix-core fused prefill (in `arch_defaults.cpp`, `STRATA_PF_F16` is only auto-enabled for Windows `gfx1151`; without it discrete RDNA3 falls back to `dequant` + `hipBLAS` FP16).
  - `STRATA_HIP_WMMA=1`: enables `gfx11` matrix-core prompt attention (`STRATA_PA_GFX11=1` in `qsa_prompt_attn.cu`, which is opt-in on `gfx11` vs default-on on Linux `gfx12`).
- **16 GB RDNA3 KV Sizing**: Explicitly set `--kv-resident 20480` (with `--kv q4_0 --kv-grow`) to prevent `vram_fit` from walking KV residency down too aggressively.
- **Verification Status**: `v0.4.0` (`0.1.75.1` `q4_lite`) RDNA3 `T_MXFP4` kernels (`d13d372`, `46f9ca3`) are compiled in and validated on `gfx1201` (RX 9070); hardware benchmarking on `gfx1101` (RX 7800 XT) is pending.
