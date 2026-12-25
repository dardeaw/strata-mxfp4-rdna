# Strata MXFP4 RDNA — Qwen4-35B-A3B (`v0.5.0`)

**Which model do I download?** NemoChonk (Mistral 5 Nano): [`NemoChonk-Nano-95B-A7B-Ultra.strata`](#nemochonk-nano-95b-a7b-mistral-5-nano-which-model-to-download) (MXFP4).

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

Measured with `bench_protocol.py` (prefill ladder + decode scenarios, cold KV) on the production server (`--kv q4_0`, `--kv-resident 32768`, `--max-context 262144`, `--spec 4 --mtp`, `STRATA_HC_Q8=1`, `STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_MXFP4=1`, `STRATA_EXPDEC=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `--adapt-async 1`, `STRATA_ADMIT_FAIR=1`, `STRATA_ROUTE_WIN=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `--pcie-frac 0`, `STRATA_SELECT_ALT_MIN_TOKENS=1`, `STRATA_PA_FAST=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_KV_GROW=0`, `--vram-reserve-mib 1536`, VRAM at 1380 MHz), 2026-12-25, one run.

KV streaming keeps 32,768 cells per QSA layer resident in VRAM and the
full K/V in 1.41 GiB of pinned host RAM, so every length up to the
262144 context runs; the expert cache holds 4,085 slots (6.36 GiB).

Prefill (cold KV, `timings.prompt_per_second`):

| Length | Tokens | Speed | Wall |
|---:|---:|---:|---:|
| 2K | 2,050 | **3,084.1 tok/s** | 0.7 s |
| 4K | 4,043 | **4,753.7 tok/s** | 0.9 s |
| 8K | 8,195 | **5,116.8 tok/s** | 1.6 s |
| 16K | 16,212 | **5,616.1 tok/s** | 2.9 s |
| 32K | 32,365 | **5,663.2 tok/s** | 5.7 s |
| 64K | 64,830 | **5,581.1 tok/s** | 11.7 s |
| 128K | 129,591 | **5,299.2 tok/s** | 24.5 s |
| 250K | 246,630 | **4,771.3 tok/s** | 51.8 s |

Decode (`timings.predicted_per_second`, MTP drafts, acceptance in the last column, median of 3 runs). Since `v0.8.0` the model always thinks, at `low` when a request turns thinking off, so these runs include thinking and are not comparable with older tables:

| Scenario | Speed | Accept |
|---|---:|---:|
| `prose` | **127.6 tok/s** | 56.2% |
| `fib` | **160.8 tok/s** | 79.7% |
| `json` | **129.7 tok/s** | 64.8% |
| `code` | **147.5 tok/s** | 72.7% |
| `repeat` | **187.9 tok/s** | 83.3% |

Agent tool-call suite (8 tasks, `bench_protocol.py`): 8/8 passed,
151.8-196.7 tok/s.

Concurrent decode (`--batch 4`, coding prompts, temp 0, 384 tokens per stream, mean of 3 runs, wall clock including prefill). One request and the batch slots all draft with the MTP layer; each slot verifies one proposal per window:

| Streams | Aggregate |
|---:|---:|
| 1 | **162.1 tok/s** |
| 2 | **164.0 tok/s** |
| 3 | **180.4 tok/s** |
| 4 | **187.6 tok/s** |

Beyond `--batch 4` requests queue.

### Qwen3.8-Flash-Next-MXFP4 (`v0.8.0`) — RX 9070 (16 GB, gfx1201)

Measured with [`tools/bench_protocol.py`](tools/bench_protocol.py) on AMD Radeon RX 9070 (16 GB, `gfx1201`, Nobara Linux), Core Ultra 7 265K, 62 GB RAM, 2026-12-25, `STRATA_GEOMETRY=flash_next`, running `Qwen3.8-Flash-Next-MXFP4-ngramQ8-NextN.gguf` + `--mtp` (`--kv q4_0 --kv-resident 32768`, `--spec 4 --spec-min-p 0.5`, `--adapt-every 8 --adapt-decay 0.85 --adapt-swaps 256 --adapt-async 1`, `--vram-reserve-mib 1536`) with these settings for a PC with 64 GB RAM:

```sh
--resident-budget-gib 48 --prefill auto:8192
STRATA_UNBUFFERED_LOAD=1 STRATA_LEND_RESERVE=100
STRATA_PREFILL_LAYER_MAJOR=1 STRATA_LM_HIP=1 STRATA_PREFILL_LM_TOKENS=32768
STRATA_PREFILL_STREAM_MIN=8800
```

The experts do not all fit in 64 GB RAM, so some are read from the SSD. `STRATA_UNBUFFERED_LOAD=1` keeps those reads out of the page cache: with cached reads Linux moves memory that the GPU is using, and the driver then stops the GPU, for up to 29 s in our runs. Prompts were measured up to 210K tokens: 250K does not fit this RAM.

#### Prefill Ladder (`--parallel 1`, `--max-context 262144`, unique prompts after a warm-up prompt, `max_tokens=1`, 2K-16K median of 3 runs)

| Target Tokens | Actual `prompt_n` | Prefill Speed | Wall Time |
|---:|---:|---:|---:|
| 2,048 | 2,054 | **310.4 tok/s** | 6.6 s |
| 4,096 | 4,061 | **569.3 tok/s** | 7.2 s |
| 8,192 | 8,243 | **1,222.8 tok/s** | 6.8 s |
| 16,384 | 16,327 | **2,297.1 tok/s** | 7.1 s |
| 32,768 | 32,606 | **2,712.8 tok/s** | 12.1 s |
| 65,536 | 65,322 | **2,702.8 tok/s** | 24.2 s |
| 131,072 | 130,568 | **2,611.0 tok/s** | 50.1 s |
| 210,000 | 208,903 | **2,447.4 tok/s** | 85.5 s |

Short prompts wait for the SSD. About 10 GiB of the 59.8 GiB of experts fit neither in VRAM nor in RAM, and a prompt reads most of them once, at the 1.6 GB/s of this PC's SSD. With `--max-context 65536 --resident-budget-gib 52` only 4.9 GiB stay on the SSD (1.7 GB of RAM was left free, so this is the limit for 64 GB RAM):

| Target Tokens | 262K context, 48 GiB | 64K context, 52 GiB |
|---:|---:|---:|
| 2,048 | 310.4 tok/s | **535.4 tok/s** |
| 4,096 | 569.3 tok/s | **872.3 tok/s** |
| 8,192 | 1,222.8 tok/s | **1,756.4 tok/s** |
| 16,384 | 2,297.1 tok/s | **2,701.4 tok/s** |
| 32,768 | **2,712.8 tok/s** | 2,580.8 tok/s |

The first prompt after a start is slower still. We could not reproduce the higher `v0.6.0` table on this PC.

#### Decode Scenarios (Cold KV, MTP `spec=4`, median of 3 runs)

| Scenario | Temperature | Engine Speed | MTP Acceptance |
|---|---:|---:|---:|
| `prose` | 0.4 | **36.0 tok/s** | 49.0% |
| `fib` | 0.4 | **62.5 tok/s** | 85.3% |
| `json` | 0.0 | **54.1 tok/s** | 95.0% |
| `code` | 0.0 | **85.0 tok/s** | 80.9% |
| `repeat` | 0.0 | **48.7 tok/s** | 31.2% |

#### 8-Task ReAct Agent Suite
- Tool selection accuracy: **8/8 (100%)**
- Decode throughput: **48.9 – 77.7 tok/s**
- Five facts hidden in a 102,384-token prompt: **5/5** found

#### Concurrent requests (`--parallel 4`, `--max-context 32768`, coding prompts, temp 0, 384 tokens per stream, mean of 3 runs, wall clock including prefill)

| Requests | Aggregate | Slowest stream (decode) |
|---:|---:|---:|
| 1 | **64.0 tok/s** | 72.0 tok/s |
| 2 | **65.6 tok/s** | 37.0 tok/s |
| 3 | **80.8 tok/s** | 28.5 tok/s |
| 4 | **82.3 tok/s** | 21.7 tok/s |

## NemoChonk-Nano-95B-A7B (Mistral 5 Nano): which model to download

Download the **Ultra** pack, **`NemoChonk-Nano-95B-A7B-Ultra.strata`**, from [strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). It is an MXFP4 quantization: the experts are 4-bit MXFP4, the other weights 8-bit and BF16. All NemoChonk `.strata` results in this README use it.

| File | Size | Needed |
|---|---:|---|
| [`NemoChonk-Nano-95B-A7B-Ultra.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-Ultra.strata) | 50.70 GB | yes, the model |
| [`NemoChonk-Nano-95B-A7B-DMTP5.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-DMTP5.strata) | 1.08 GB | for speculative decoding (MTP), used in the results below |
| [`NemoChonk-Nano-95B-A7B-Vision.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-Vision.strata) | 1.74 GB | only for image input |
| [`tokenizer/`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/main/tokenizer) | 56 MB | yes |

```sh
hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata \
  --include "*-Ultra.strata" "*-DMTP5.strata" "*-Vision.strata" "tokenizer/*" \
  --local-dir models/nemochonk
```

## Results — NemoChonk-Nano-95B-A7B (RX 9070 16 GB)

Mistral 5 NemoChonk support (upstream `strata-nemochonk` engine, PR #10138) merged into this fork on `feat/mistral5-nemochonk-nano` (PR #1), including the fork's ncx engine work, mixed-batch serve slots and KV quantization (`bf16|q8_0|q4_0`). Three silent-launch bugs found during bring-up are fixed since `v0.7.9`: the gfx12 WMMA indexer scorer was never dispatched on HIP (`__GFX12__` is a device-pass-only macro in a host function) and had two indexing bugs; the fused GDP WY gram kernel exceeded the gfx1201 LDS limit (and computed the transposed gram); the HIP grouped-expert kernels exceeded LDS and only computed the first 16 pairs per work item. `v0.7.10` restores 56-pair weight reuse on HIP within the LDS budget — B fragments decoded once per k-tile and reused across four register-held pair-tiles, activations read from global memory — and turns GDP WY off on RDNA4 (re-measured at 3.06 ms/token vs ~0.05 for the recurrence once the kernels actually launch). `nc_unit_test` is fully green (62 checks).

Measured with `bench_protocol.py` (prefill ladder + decode scenarios, cold KV) on the production server (ncx engine, `Ultra` `.strata` pack + `DMTP5`, `--ctx 262144 --vram-reserve-mib 1024 --spec 1`, `perf.conf` below, chars/token 5.073), 2026-12-25, prefill one run, no game session on the GPU.

Prefill (cold KV, `timings.prompt_per_second`):

| Length | Tokens | Speed | Wall |
|---:|---:|---:|---:|
| 2K | 2,049 | **1,368.2 tok/s** | 1.5 s |
| 4K | 4,057 | **2,192.6 tok/s** | 1.9 s |
| 8K | 8,210 | **3,390.5 tok/s** | 2.4 s |
| 16K | 16,279 | **3,946.6 tok/s** | 4.1 s |
| 32K | 32,535 | **3,972.5 tok/s** | 8.2 s |
| 64K | 65,192 | **3,913.7 tok/s** | 16.7 s |
| 128K | 130,390 | **3,699.2 tok/s** | 35.3 s |
| 250K | 248,064 | **3,055.6 tok/s** | 81.3 s |

Decode (`timings.predicted_per_second`; speculative decoding runs only at temperature 0; median of 3 runs):

| Scenario | Mode | Speed |
|---|---|---:|
| `prose` | AR, temp 0.4 | **67.2 tok/s** |
| `fib` | AR, temp 0.4 | **62.2 tok/s** |
| `json` | speculative, temp 0 | **68.7 tok/s** |
| `code` | speculative, temp 0 | **80.1 tok/s** |
| `repeat` | speculative, temp 0 | **183.6 tok/s** |

Agent tool-call suite (8 tasks, `bench_protocol.py`): 8/8 passed,
74.6-101.7 tok/s. (The nc engine with the UD-Q4_K_XL GGUF measured 395-417 tok/s prefill / 58-114 tok/s decode with MTP in `v0.7.9`; it remains available as the alternative engine.)

Concurrent requests (`--parallel 4`, `--ctx 262144`, coding prompts, temp 0, 384 tokens per stream, mean of 3 runs, wall clock including prefill):

| Requests | Aggregate | Slowest stream (decode) |
|---:|---:|---:|
| 1 | **74.4 tok/s** | 80.8 tok/s |
| 2 | **91.0 tok/s** | 50.6 tok/s |
| 3 | **105.7 tok/s** | 40.0 tok/s |
| 4 | **116.1 tok/s** | 33.6 tok/s |

With `--parallel N` the ncx engine decodes all running requests in one mixed batch and shares prefill time fairly: the least-served prompt goes next in chunks of 4096 tokens, and running streams get decode time between chunks. While a 60K prompt was read beside two decoding streams, a short request that arrived later got its first token after 2.1 s, the streams paused for at most 1.7 s, and the long prompt took 26.0 s to its first token (16.4 s with only one short request beside it, measured with 8192-token chunks). A request running alone uses the single-stream path with full prefill chunks and MTP; in a mixed batch nothing is drafted. A request that arrives while a long prompt is being read alone can wait for that chunk (up to 32K tokens, about 8 s).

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

Lossless `ncx` prefill/decode optimization milestone on Nobara Linux (RX 9070 16 GB, ROCm 7.2.4 / AMD clang 22.0.0git, `DMTP5` + `Vision` on CPU). The results below are for `NemoChonk-Nano-95B-A7B-Ultra.strata`; the `Compact` pack has not been re-measured with this build.

### Key Optimizations (`v0.7.13`)
- **Lossless INT8 WMMA grouped experts (`NCX_GRP_I8=3`)**: `v_wmma_i32_16x16x16_iu8` across `DC_MX` / `DC_E8P` / `DC_S3`, 128-K pure `i32` accumulation for `DC_E8P`/`DC_S3`, 2 KiB `s_e8p[256]` resident in LDS with single scale load per 128-K step, and MLP load split (`0` register spills, `167 VGPR`).
- **Per-token W1 activation deduplication**: `k_tok_act8_i8_prep` quantizes + FWHT-128 rotates each unique token once instead of `~10×` per pair (`flags=3` on 100% of `Compact.strata` experts).
- **Compact WY recurrence (`NCX_WY_B16=1`, `NCX_FORCE_WY=1`)**: `GdpWyB16` (3.07× smaller than `GdpWyBlock`), fused BF16 WMMA `k_gdp_wy_b16_gfwu`, warp-local `d_gdp_wy_invert_warp<1|2|4|8>`, and `hh_outer` indexing fix in `k_gdp_wy_b16_prepare` (`GGUF T=77` `out_cos 0.103 → 0.9999896`).
- **2D-parallel `conv1d` prefill**: `k_gdp_conv1d_silu_qkv_2d` + race-free state update (`g_conv`: `0.024 → 0.011 ms/tok`, **2.18×**).
- **KV resident + `pp_begin` chunk upgrade (`NCX_KV_RESIDENT=32768`)**: keeps 8 DSA layers resident in VRAM with pinned-mapped host overflow; fixed `pp_begin` to re-borrow a larger chunk when a bigger prompt arrives after a shorter prefill-only request.
- **Dual-stream PCIe overlap (`NCX_PP_DEFER=1`, `NCX_PP_STAGE=192`, `NCX_TRUNK_I8=1`)**: Do **NOT** enable `NCX_ST_PRIO=1` on ROCm 7.2.4 / `gfx1201` — `hipStreamCreateWithPriority` causes a cross-stream race resulting in interleaved/garbled thinking output (even at 55 tokens).
- **Experimental W4A4 gate (`NCX_EXPERT_IU4=0` default OFF)**: `v_wmma_i32_16x16x32_iu4` path is kept gated off because `DC_E8P` + W4A4 activation quantization collapsed tool calling (`agent 0/8`, `long2k` repetition) while `NOCOPY` compute stayed flat (`0.333` vs `0.331 ms/tok`).

### Long-prompt and throughput update
- **Super-chunk prefill**: up to 8 chunks of 4096 tokens go through each layer together, so an expert is uploaded once per 32K tokens.
- **K/V growth (`NCX_KV_GROW`, on by default)**: a context longer than `NCX_KV_RESIDENT` moves its K/V into VRAM lent by the coldest hot expert slots, in steps of 32768 cells, instead of reading it from host memory. The slots return when a new short context starts.
- **128 x 128 index scoring**: a quarter of the memory traffic of the 32 x 32 block, with bit-identical output (20000-token comparison).
- **Copy stream on its own hardware queue**: HIP maps streams to four queues in creation order; the copy stream used to share the compute queue.
- **CPU experts during speculation (`NCX_CPU_EXPERTS=16`, `NCX_SPEC_CPU=1`)**, with `--spec 1` in the server config.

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
Environment="NCX_TRUNK_I8=1"
Environment="NCX_MX_SPEC=1"
Environment="NCX_GEMM_V=7"
Environment="NCX_POOL_HEAT=1"
Environment="NCX_HEAT_MARGIN=1"
Environment="NCX_VICTIM_LFU=1"
Environment="NCX_CPU_EXPERTS=16"
Environment="NCX_SPEC_CPU=1"
```

### Results — RX 9070 16 GB (`gfx1201`)

#### Direct `ncx bench`, long contexts (`Ultra`, K/V in host memory → K/V growth)
| Context | Prefill before | Prefill after | Decode at that depth before | after |
|---|---:|---:|---:|---:|
| `98304` | `2468.0 tok/s` | **`3801.4 tok/s`** | `40.5 tok/s` | **`59.4 tok/s`** |
| `250000` | `1426.1 tok/s` | **`3216.8 tok/s`** | `27.5 tok/s` | **`39.2 tok/s`** |

#### Live `bench_protocol.py` (`nemochonk-serve`, `Ultra`, `ratio=5.073`, one run, no game session on the GPU)
| Prefill | `prompt_n` | `prefill_tps` | `prefill_ms` |
|---|---:|---:|---:|
| `pp2048` | `2048` | **`1420.9 tok/s`** | `1441.4 ms` |
| `pp4096` | `4059` | **`2304.9 tok/s`** | `1761.0 ms` |
| `pp8192` | `8212` | **`3619.5 tok/s`** | `2268.8 ms` |
| `pp16384` | `16279` | **`3996.3 tok/s`** | `4073.5 ms` |
| `pp32768` | `32535` | **`4025.8 tok/s`** | `8081.6 ms` |
| `pp65536` | `65194` | **`4024.3 tok/s`** | `16200.0 ms` |
| `pp131072` | `130389` | **`3697.0 tok/s`** | `35269.3 ms` |
| `pp250000` | `248062` | **`3220.1 tok/s`** | `77034.6 ms` |

Speculative decoding (history lookup + `DMTP5`) runs only at temperature 0; the other rows are plain autoregressive decoding.

| Decode Scenario | `temp` | Mode | `predicted_n` | `decode_tps` |
|---|---:|---|---:|---:|
| `prose` | `0.4` | AR | `256` | **`62.1 tok/s`** |
| `fib` | `0.4` | AR | `256` | **`60.6 tok/s`** |
| `json` | `0.0` | speculative | `43` | **`65.7 tok/s`** |
| `code` | `0.0` | speculative | `128` | **`80.9 tok/s`** |
| `repeat` | `0.0` | speculative | `256` | **`179.5 tok/s`** |

- **Agent suite**: **`8/8 ok=True`** (`69.0–102.2 tok/s`)
- **Live smoke** (`v0.7.13`, `Compact`, not repeated for this update): `factual='Paris'`, `long2k='Dog'`, `tool=read_file` (`finish: tool_calls`), `vision` `64×64` `'Red'` / `'Blue'`
