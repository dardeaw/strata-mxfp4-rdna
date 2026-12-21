# Strata MXFP4 RDNA — Qwen4-35B-A3B (`v0.5.0`)

Branch of `strata-mxfp4-rdna` (`qwen4-35b-a3b`) rebased onto upstream **Strata `0.1.75.1`** (`STRATA_GEOMETRY=q4_lite`) with **Qwen4-35B-A3B-MXFP4_MOE** (`N=2048, HC=4, D=8192, LR=256, K=8, NE=256, n_ff=512, HV=32`, 16:2 GQA) + **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) optimizations for **AMD RDNA4 (`gfx1201`)** and **RDNA3 (`gfx11`)**.

## Key Changes (`v0.5.0` / engine `0.1.75.1` `q4_lite`)

- **Upstream `0.1.75.1` + `q4_lite` Geometry**: Native `q4_lite` geometry (`engine/include/strata/core/geometries/q4_lite.hpp`) with `.attn_qkv_gate.weight` split handling in `engine/src/core/native_dense.cpp`.
- **Prefill — RDNA4 & RDNA3 `MXFP4` + `hipBLASLt` + `q4_0` WMMA**:
  - Ported `T_MXFP4` (`type 39`) fused prefill kernels in `engine/src/prefill/moe_fused_iq.cu` for RDNA4 (`native_w11_kernel`) and RDNA3 (`native_h11p_kernel` / `native_f16_kernel`), including `kvalues_fp4` table initialization and `GU256` exclusion for `T_MXFP4`.
  - Enabled `hipBLASLt` top-4 heuristic auto-tune in `engine/src/prefill/gemm.cu` with token-range bucketing (`0f088c2ec`) so chunked prompts avoid per-chunk re-tuning.
  - Ported RDNA4 `q4_0` WMMA prompt attention (`145aba19e`) in `engine/src/kernels/cuda/qsa_prompt_attn.cu`.
- **Decode — `MXFP4` + `DFlash2` + `2048` Unroll**:
  - Ported `MXFP4` (`type 39`) `vec_dot_mxfp4_q8_1`, `Split<39>`, `EdGrid<39>`, `ed_gu_mxfp4_rows`, and `dq_mxfp4` in `engine/src/kernels/cuda/iq_kernels.cu`.
  - Added `N=2048` `STRATA_SMALL_UNR` fast paths in `engine/src/kernels/cuda/native_bf16.cu` and `engine/src/kernels/cuda/verify_kernels.cu`.
  - Updated `DFlash2` drafter (`engine/src/core/dflash2.cpp`, `engine/src/kernels/cuda/dflash2.cu`) for `N=2048, NH=16, NKV=2`.

- **Vision (Multimodal Image Reading)**:
  - Built `strata-vision` (own Qwen vision tower, CPU mode) for picture encoding.
  - Uses `mmproj-BF16.gguf` (903 MB, `qwen3vl_merger`) from `unsloth/Qwen4-35B-A3B-GGUF`.
  - Server config adds `"vision"` section; engine receives `--vision` flag.
  - Verified: red image → "red", four-quadrant → correct color identification.

## Results — RX 9070 16 GB (`gfx1201`, Nobara Linux)

Measured with `bench_protocol.py` (prefill ladder + decode scenarios, cold KV) on the production server (`--kv q4_0`, `--kv-resident 32768`, `--max-context 262144`, `--spec 7 --draft dflash2`, `STRATA_HC_Q8=1`, `STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_MXFP4=1`, `STRATA_EXPDEC=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `--adapt-async 1`, `STRATA_ADMIT_FAIR=1`, `STRATA_BATCH_DF2=0`, `STRATA_BATCH_KV_GROW=0`, `--vram-reserve-mib 1536`, VRAM at 1380 MHz), engine v0.7.7, 2026-12-12.

KV streaming keeps 32,768 cells per QSA layer resident in VRAM and the
full K/V in 1.41 GiB of pinned host RAM, so every length up to the
262144 context runs; the expert cache holds 4,267 slots (6.64 GiB).

Prefill (cold KV, `timings.prompt_per_second`):

| Length | Tokens | Speed | Wall |
|---:|---:|---:|---:|
| 2K | 2,046 | **3,075.8 tok/s** | 0.7 s |
| 4K | 4,036 | **4,616.8 tok/s** | 0.9 s |
| 8K | 8,179 | **4,915.3 tok/s** | 1.7 s |
| 16K | 16,170 | **5,253.2 tok/s** | 3.1 s |
| 32K | 32,284 | **5,171.0 tok/s** | 6.3 s |
| 64K | 64,664 | **5,276.8 tok/s** | 12.3 s |
| 128K | 129,254 | **5,065.1 tok/s** | 25.6 s |
| 250K | 246,011 | **4,484.1 tok/s** | 55.0 s |

Decode (`timings.predicted_per_second`, DFlash2 acceptance in parentheses):

| Scenario | Speed | Accept |
|---|---:|---:|
| `prose` | **91.0 tok/s** | 59.5% |
| `fib` | **121.2 tok/s** | 57.4% |
| `json` | **128.1 tok/s** | 69.5% |
| `code` | **145.6 tok/s** | 77.2% |
| `repeat` | **98.2 tok/s** | 54.9% |

Agent tool-call suite (8 tasks, `bench_protocol.py`): 8/8 passed,
78.7-123.9 tok/s.

Concurrent decode (coding prompts, 384 tok/stream, aggregate tokens/s): c1 123.4, c2 124.0, c4 164.3, c8 166.5 — the ceiling is ~165 tok/s at 4+ streams; beyond `--batch 4` it is queueing, not parallelism.

## Results — NemoChonk-Nano-95B-A7B (`v0.7.9`, RX 9070 16 GB)

Mistral 5 NemoChonk support (upstream `strata-nemochonk` engine, PR #10138) merged into this fork on `feat/mistral5-nemochonk-nano` (PR #1), including the fork's ncx engine work, mixed-batch serve slots and KV quantization (`bf16|q8_0|q4_0`). Three silent-launch bugs found during bring-up are fixed in `v0.7.9`: the gfx12 WMMA indexer scorer was never dispatched on HIP (`__GFX12__` is a device-pass-only macro in a host function) and had two indexing bugs; the fused GDP WY gram kernel exceeded the gfx1201 LDS limit (and computed the transposed gram); the HIP grouped-expert kernels exceeded LDS and only computed the first 16 pairs per work item. `nc_unit_test` is fully green again (62 checks). Until the ncx grouped path regains its 56-pair weight reuse within the LDS budget (register-held pair tiles), production serving on the RX 9070 uses the nc engine with the UD-Q4_K_XL GGUF below.

Measured with `bench_protocol.py` (prefill ladder + decode scenarios, cold KV) on the production server (`strata-nemochonk --model UD-Q4_K_XL-00001-of-00002.gguf --ctx 131072 --kv q8_0 --mtp-gguf mtp-...-Q8_0.gguf --mtp-depth 2`, chars/token 5.069), engine v0.7.9, 2026-12-21.

Prefill (cold KV, `timings.prompt_per_second`):

| Length | Tokens | Speed | Wall |
|---:|---:|---:|---:|
| 2K | 2,047 | **404.8 tok/s** | 5.1 s |
| 4K | 4,054 | **416.8 tok/s** | 9.8 s |
| 8K | 8,202 | **409.3 tok/s** | 20.1 s |
| 16K | 16,263 | **410.9 tok/s** | 39.6 s |
| 32K | 32,508 | **406.0 tok/s** | 80.1 s |
| 64K | 65,136 | **395.0 tok/s** | 165.0 s |

Decode (`timings.predicted_per_second`, MTP acceptance in parentheses):

| Scenario | Speed | Accept |
|---|---:|---:|
| `prose` | **58.0 tok/s** | 39.7% |
| `fib` | **62.7 tok/s** | 73.6% |
| `json` | **59.0 tok/s** | 59.0% |
| `code` | **74.6 tok/s** | 75.5% |
| `repeat` | **113.7 tok/s** | 100.0% |

Agent tool-call suite (8 tasks, `bench_protocol.py`): 8/8 passed,
68.7-92.9 tok/s.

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

## Deploying to production

Releases are annotated tags on `main` (see CHANGELOG.md). The production
host deploys a tag with its host-local `deploy-prod.sh` (kept outside this
repo by design — run it with `--help` there): it builds the engine only
when `engine/` changed, flips a versioned binary symlink, checks out the
tag, restarts the service, and verifies. Rollback is one flag
(`--rollback`). Client configuration for agent harnesses:
[docs/AGENT_CLIENTS.md](docs/AGENT_CLIENTS.md).

## Agent clients

Connecting an agent harness (OpenCode, DSH, Codex, or any OpenAI-/Anthropic-/
Responses-compatible client)? See [Configuring Agent Clients](docs/AGENT_CLIENTS.md):
endpoint and auth, thinking controls, model-card sampling presets, repeated-history
washing, and copy-paste client configurations that avoid the settings that make
non-thinking models loop.
