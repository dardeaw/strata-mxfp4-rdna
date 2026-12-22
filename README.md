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

### Qwen3.8-Flash-Next-MXFP4 (`v0.6.0`) — RX 9070 (16 GB, gfx1201)

Measured with [`tools/bench_protocol.py`](tools/bench_protocol.py) on AMD Radeon RX 9070 (16 GB, `gfx1201`, Nobara Linux), `STRATA_GEOMETRY=flash_next`, running `Qwen3.8-Flash-Next-MXFP4-ngramQ8-NextN.gguf` + `--mtp` (`--kv q4_0`, `--spec 4 --spec-min-p 0.5`, `--adapt-every 8 --adapt-decay 0.85 --adapt-swaps 256 --adapt-async 1`, `--vram-reserve-mib 1536`):

#### Prefill Ladder (`--parallel 1`, `--max-context 262144`, Cold context, unique nonce, `max_tokens=1`)

| Target Tokens | Actual `prompt_n` | Prefill Speed | Wall Time |
|---:|---:|---:|---:|
| 2,048 | 2,055 | **807.1 tok/s** | 2.6 s |
| 4,096 | 4,065 | **1,162.5 tok/s** | 3.5 s |
| 8,192 | 8,250 | **1,999.4 tok/s** | 4.2 s |
| 16,384 | 16,340 | **2,464.0 tok/s** | 6.7 s |
| 32,768 | 32,632 | **2,580.0 tok/s** | 12.7 s |
| 65,536 | 65,380 | **2,511.6 tok/s** | 26.1 s |
| 131,072 | 130,678 | **2,589.0 tok/s** | 50.6 s |
| 250,000 | 248,718 | **2,343.3 tok/s** | 106.3 s |

#### Decode Scenarios (Cold KV, MTP `spec=4`)

| Scenario | Temperature | Engine Speed | MTP Acceptance |
|---|---:|---:|---:|
| `prose` | 0.4 | **59.2 tok/s** | 60.9% |
| `fib` | 0.4 | **83.8 tok/s** | 82.9% |
| `json` | 0.0 | **70.8 tok/s** | 78.0% |
| `code` | 0.0 | **99.5 tok/s** | 84.1% |
| `repeat` | 0.0 | **83.2 tok/s** | 77.8% |

#### 8-Task ReAct Agent Suite
- Tool selection accuracy: **8/8 (100%)**
- Decode throughput: **80.0 – 115.9 tok/s**

#### 4-Way Concurrency Decode (`--parallel 4`, `--max-context 32768`, `max_tokens=128`, `temperature=0.0`)

| Concurrency | Wall Time | Total Tokens | Aggregate Throughput | Avg Per-Stream Speed |
|---:|---:|---:|---:|---:|
| `c=1` | 2.38 s | 128 | **53.7 tok/s** | 89.8 tok/s |
| `c=2` | 5.87 s | 256 | **43.6 tok/s** | 32.6 tok/s |
| `c=3` | 7.77 s | 384 | **49.4 tok/s** | 24.2 tok/s |
| `c=4` | 9.11 s | 512 | **56.2 tok/s** | 20.1 tok/s |

## Results — NemoChonk-Nano-95B-A7B (`v0.7.11`, RX 9070 16 GB)

Mistral 5 NemoChonk support (upstream `strata-nemochonk` engine, PR #10138) merged into this fork on `feat/mistral5-nemochonk-nano` (PR #1), including the fork's ncx engine work, mixed-batch serve slots and KV quantization (`bf16|q8_0|q4_0`). Three silent-launch bugs found during bring-up are fixed since `v0.7.9`: the gfx12 WMMA indexer scorer was never dispatched on HIP (`__GFX12__` is a device-pass-only macro in a host function) and had two indexing bugs; the fused GDP WY gram kernel exceeded the gfx1201 LDS limit (and computed the transposed gram); the HIP grouped-expert kernels exceeded LDS and only computed the first 16 pairs per work item. `v0.7.10` restores 56-pair weight reuse on HIP within the LDS budget — B fragments decoded once per k-tile and reused across four register-held pair-tiles, activations read from global memory — and turns GDP WY off on RDNA4 (re-measured at 3.06 ms/token vs ~0.05 for the recurrence once the kernels actually launch). `nc_unit_test` is fully green (62 checks).

Measured with `bench_protocol.py` (prefill ladder + decode scenarios, cold KV) on the production server (ncx engine, Compact `.strata` pack, `--ctx 131072 --vram-reserve-mib 1024`, chars/token 5.073), engine v0.7.11, 2026-12-21. The ladder ran right after a 32K warmup request, so the expert pool was warm for generic English text (a cold-pool run of the same ladder measures 952-1006 tok/s; direct `ncx bench` reaches ~1900 tok/s at 32K).

Prefill (cold KV, `timings.prompt_per_second`):

| Length | Tokens | Speed | Wall |
|---:|---:|---:|---:|
| 2K | 2,048 | **1,399.9 tok/s** | 1.6 s |
| 4K | 4,056 | **1,887.2 tok/s** | 2.3 s |
| 8K | 8,212 | **1,704.0 tok/s** | 4.8 s |
| 16K | 16,278 | **1,809.9 tok/s** | 9.2 s |
| 32K | 32,537 | **1,789.1 tok/s** | 18.4 s |
| 64K | 65,193 | **1,772.4 tok/s** | 37.0 s |

Decode (`timings.predicted_per_second`; no draft model loaded in this configuration):

| Scenario | Speed |
|---|---:|
| `prose` | **49.2 tok/s** |
| `fib` | **48.4 tok/s** |
| `json` | **52.0 tok/s** |
| `code` | **52.6 tok/s** |
| `repeat` | **53.0 tok/s** |

Agent tool-call suite (8 tasks, `bench_protocol.py`): 8/8 passed,
53.4-61.4 tok/s. (The nc engine with the UD-Q4_K_XL GGUF measured 395-417 tok/s prefill / 58-114 tok/s decode with MTP in `v0.7.9`; it remains available as the alternative engine.)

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

---

## NemoChonk-Nano-95B-A7B — RX 9070 16 GB (`gfx1201`, `v0.7.13`)

Lossless `ncx` prefill/decode optimization milestone on Nobara Linux (RX 9070 16 GB, ROCm 7.2.4 / AMD clang 22.0.0git, `NemoChonk-Nano-95B-A7B-Compact.strata` + `DMTP5` + `Vision` on CPU).

### Key Optimizations (`v0.7.13`)
- **Lossless INT8 WMMA grouped experts (`NCX_GRP_I8=3`)**: `v_wmma_i32_16x16x16_iu8` across `DC_MX` / `DC_E8P` / `DC_S3`, 128-K pure `i32` accumulation for `DC_E8P`/`DC_S3`, 2 KiB `s_e8p[256]` resident in LDS with single scale load per 128-K step, and MLP load split (`0` register spills, `167 VGPR`).
- **Per-token W1 activation deduplication**: `k_tok_act8_i8_prep` quantizes + FWHT-128 rotates each unique token once instead of `~10×` per pair (`flags=3` on 100% of `Compact.strata` experts).
- **Compact WY recurrence (`NCX_WY_B16=1`, `NCX_FORCE_WY=1`)**: `GdpWyB16` (3.07× smaller than `GdpWyBlock`), fused BF16 WMMA `k_gdp_wy_b16_gfwu`, warp-local `d_gdp_wy_invert_warp<1|2|4|8>`, and `hh_outer` indexing fix in `k_gdp_wy_b16_prepare` (`GGUF T=77` `out_cos 0.103 → 0.9999896`).
- **2D-parallel `conv1d` prefill**: `k_gdp_conv1d_silu_qkv_2d` + race-free state update (`g_conv`: `0.024 → 0.011 ms/tok`, **2.18×**).
- **KV resident + `pp_begin` chunk upgrade (`NCX_KV_RESIDENT=32768`)**: keeps 8 DSA layers resident in VRAM with pinned-mapped host overflow; fixed `pp_begin` to re-borrow a larger chunk when a bigger prompt arrives after a shorter prefill-only request.
- **Dual-stream PCIe overlap & stream priority (`NCX_PP_DEFER=1`, `NCX_PP_STAGE=192`, `NCX_ST_PRIO=1`, `NCX_TRUNK_I8=1`)**: `hipStreamCreateWithPriority` sets compute stream `st` to highest priority and copy stream `stc` to lowest priority, cutting VRAM/L2 contention during both prefill and decode (`g_rec`: `0.050 → 0.039 ms/tok`).
- **Experimental W4A4 gate (`NCX_EXPERT_IU4=0` default OFF)**: `v_wmma_i32_16x16x32_iu4` path is kept gated off because `DC_E8P` + W4A4 activation quantization collapsed tool calling (`agent 0/8`, `long2k` repetition) while `NOCOPY` compute stayed flat (`0.333` vs `0.331 ms/tok`).

### Champion Production Config (`perf.conf`)
```ini
[Service]
Environment="NCX_GRP_DB=1"
Environment="NCX_GRP_I8=3"
Environment="NCX_FORCE_WY=1"
Environment="NCX_WY=1"
Environment="NCX_WY_B16=1"
Environment="NCX_KV_RESIDENT=32768"
Environment="NCX_PP_DEFER=1"
Environment="NCX_PP_STAGE=192"
Environment="NCX_ST_PRIO=1"
Environment="NCX_TRUNK_I8=1"
```

### Results — RX 9070 16 GB (`gfx1201`)

#### Direct `ncx bench` (`--ids 4096,32768`)
| Metric | Handover Baseline | `v0.7.13` Champion | Speedup |
|---|---:|---:|---:|
| `pp4096` | — | **`2177.8 tok/s`** (`1.88s`) | — |
| `pp32768` | `1894.3 tok/s` | **`2793.1 tok/s`** (`11.73s`) | **`+47.5%`** |
| `NCX_PP_NOCOPY=1` ceiling (`pp32768`) | — | `2989.6 tok/s` (`10.96s`) | — |

#### Live `bench_protocol.py` (`nemochonk-serve`, `ratio=5.069`, fresh run)
| Prefill | `prompt_n` | `prefill_tps` | `prefill_ms` |
|---|---:|---:|---:|
| `pp2048` | `2046` | **`1603.2 tok/s`** | `1276.2 ms` |
| `pp4096` | `4055` | **`2145.3 tok/s`** | `1890.1 ms` |
| `pp8192` | `8203` | **`2186.0 tok/s`** | `3752.5 ms` |
| `pp16384` | `16263` | **`2367.9 tok/s`** | `6868.2 ms` |
| `pp32768` | `32510` | **`2344.6 tok/s`** | `13866.1 ms` |

| Decode Scenario | `temp` | `predicted_n` | `decode_tps` |
|---|---:|---:|---:|
| `prose` | `0.4` | `256` | **`58.7 tok/s`** |
| `fib` | `0.4` | `256` | **`67.2 tok/s`** |
| `json` | `0.0` | `43` | **`49.9 tok/s`** |
| `code` | `0.0` | `128` | **`58.5 tok/s`** |
| `repeat` | `0.0` | `256` | **`129.3 tok/s`** |

- **Agent suite**: **`8/8 ok=True`**
- **Live smoke**: `factual='Paris'`, `long2k='Dog'`, `tool=read_file` (`finish: tool_calls`), `vision` `64×64` `'Red'` / `'Blue'`
