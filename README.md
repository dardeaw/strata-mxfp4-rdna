# Strata MXFP4 RDNA — Qwen4-35B-A3B (`qwen4-35b-a3b`)

Branch of `strata-mxfp4-rdna` adapted and tuned for **Qwen4-35B-A3B-MXFP4_MOE** (`N=2048, HC=4, D=8192, LR=256, K=8, NE=256, n_ff=512, HV=32`, 16-head QSA) with **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) on AMD RDNA4 (`gfx1201`).

## Key Changes (`v0.3.1` / engine `0.1.62`)

- **Model & QSA Geometry**: Updated architecture dimensions (`N=2048, D=8192, LR=256, K=8, NE=256, n_ff=512`, 16-head QSA) across core, prefill, and CUDA/HIP kernels.
- **Prefill (`hipBLASLt` heuristic + Fused INT8 MMQ)**:
  - Enabled `hipBLASLt` heuristic fallback (`hipblasLtMatmulAlgoGetHeuristic`) in `src/prefill/gemm.cu` when no pre-tuned table exists (e.g. `gfx1201`).
  - Enabled `STRATA_PREFILL_MMQ=ON` (`STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_MXFP4=1`) with `n_ff=512` fused MoE kernels (`src/prefill/moe_fused_iq.cu`).
  - Fixed `fused_swiglu_quant_fp8_kernel` (`1024/512`) and `--kv q4_sym` WMMA prompt attention stability.
- **Decode (`MXFP4 EXPDEC`, `HC_Q8`, `DFlash2`, `2048` unroll)**:
  - Added `MXFP4` (`type 39`) `EXPDEC` gate/up kernel (`EdGrid<39>`, `ed_gu_mxfp4_rows`) in `src/kernels/cuda/iq_kernels.cu`.
  - Fixed `HC_Q8` `Q8_KC = 512` alignment for `N=2048, D=8192` in `src/kernels/cuda/fused_gr.cu`.
  - Added `2048`-dim `STRATA_SMALL_UNR` fast paths in `src/kernels/cuda/native_bf16.cu` and `src/kernels/cuda/verify_kernels.cu`.
  - Enabled `RadixArk/Qwen4-35B-A3B-Dflash2` (`NKV=2, GQA=8, N=2048`).

## Results — RX 9070 16 GB (`gfx1201`, Nobara Linux)

Measured with `bench_qwen4.py qwen4-35b --quick` (`--kv q4_sym`, `--max-context 131072`, `--spec 7 --draft dflash2`, `LimitMEMLOCK=infinity`, `STRATA_HC_Q8=1`, `STRATA_PF_FUSED_MXFP4=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `--adapt-async 1`):

| Prefill Length | Speed | Wall |
|---:|---:|---:|
| 2K (`1,733` tok) | **2,409.0 tok/s** | 0.9 s |
| 4K (`3,362` tok) | **3,208.0 tok/s** | 1.1 s |
| 8K (`6,618` tok) | **3,816.4 tok/s** | 1.8 s |
| 16K (`13,104` tok) | **4,154.6 tok/s** | 3.2 s |
| 32K (`26,147` tok) | **4,075.3 tok/s** | 6.5 s |
| 65K (`52,487` tok) | **4,320.9 tok/s** | 12.3 s |
| 131K (`104,368` tok) | **4,339.9 tok/s** | 24.2 s |

| Decode Scenario | Speed |
|---|---:|
| `short` | **65.70 tok/s** |
| `prose` | **68.70 tok/s** |
| `code` | **93.30 tok/s** |
| `json` | **120.80 tok/s** |

## Quick Build & Run

```bash
cmake -B build-hip -G Ninja \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSTRATA_PREFILL_MMQ=ON
cmake --build build-hip -j$(nproc) --target strata

python3 -m serve.server --engine strata --config strata-qwen4-35b-mxfp4.json --port 8081
```
