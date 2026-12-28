# Strata MXFP4 RDNA — Qwen4-35B-A3B (`v0.5.0`)

**Which model do I download?** NemoChonk (Mistral 5 Nano): [`NemoChonk-Nano-95B-A7B-Ultra.strata`](#nemochonk-nano-95b-a7b-mistral-5-nano-which-model-to-download) (MXFP4).

Branch of `strata-mxfp4-rdna` (`qwen4-35b-a3b`) rebased onto upstream **Strata `0.1.75.1`** (`STRATA_GEOMETRY=q4_lite`) with **Qwen4-35B-A3B-MXFP4_MOE** (`N=2048, HC=4, D=8192, LR=256, K=8, NE=256, n_ff=512, HV=32`, 16:2 GQA) + **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) optimizations for **AMD RDNA4 (`gfx1201`)** and **RDNA3 (`gfx11`)**.

## Performance

RX 9070 16 GB, 262K context, `v0.8.1` (Mistral 5 Nano text generation, concurrent requests and tool calls: `v0.8.2`), in tok/s. The fastest model in each row is bold.

### Prompt processing

| Prompt | Qwen4 35B | Mistral 5 Nano | Qwen3.8 Flash Next |
|---|---:|---:|---:|
| 2K | **3,085** | 1,329 | 471 |
| 4K | **4,725** | 2,231 | 815 |
| 8K | **5,315** | 3,477 | 1,666 |
| 16K | **5,549** | 3,919 | 2,648 |
| 32K | **5,600** | 3,940 | 2,688 |
| 64K | **5,546** | 3,821 | 2,732 |
| 128K | **5,270** | 3,554 | 2,609 |
| 250K | **4,755** | 2,868 | 2,471 (210K) |

### Text generation (one request)

| Scenario | Qwen4 35B | Mistral 5 Nano | Qwen3.8 Flash Next |
|---|---:|---:|---:|
| Prose | **121.7** | 77.7 | 40.8 |
| Fibonacci | **151.4** | 73.4 | 65.7 |
| JSON | **122.3** | 66.9 | 55.2 |
| Code | **143.2** | 78.3 | 87.9 |
| Repeated sentence | **181.5** | 177.0 | 67.6 |

### Concurrent requests (total of all streams)

| Requests | Qwen4 35B | Mistral 5 Nano | Qwen3.8 Flash Next (32K context) |
|---:|---:|---:|---:|
| 1 | **176.1** | 76.0 | 66.1 |
| 2 | **161.9** | 102.5 | 71.8 |
| 3 | **181.1** | 114.8 | 81.6 |
| 4 | **185.3** | 120.3 | 83.2 |

### Tool calls (8 tasks)

| | Qwen4 35B | Mistral 5 Nano | Qwen3.8 Flash Next |
|---|---:|---:|---:|
| Correct | 8/8 | 8/8 | 8/8 |
| Speed | 127–198 | 68–102 | 61–92 |

How it was measured: [`tools/bench_protocol.py`](tools/bench_protocol.py) with an empty K/V cache. Prompts and generation are the median of 3 runs, except Qwen3.8 Flash Next from 64K up (one run). Concurrent requests are the mean of 3 runs (Mistral 5 Nano: 6): coding prompts, 384 tokens per request, prompt time included. Tool calls ran once.

- **Qwen4 35B** always thinks, at least at `low`, so its generation speeds include thinking.
- **Mistral 5 Nano** drafts tokens at any temperature, also with several requests at once. Its long prompts got slower over three runs in a row (250K: 3,020 / 2,868 / 2,850); an older build does the same.
- **Qwen3.8 Flash Next** does not fit in 64 GB RAM, so some experts are read from the SSD. This slows short prompts, and prompts above 210K were not measured.

### Test system

| Hardware | |
|---|---|
| GPU | AMD Radeon RX 9070 16 GB (`gfx1201`, RDNA4), 220 W power limit |
| CPU | Intel Core Ultra 7 265K, 20 cores |
| RAM | 64 GB DDR5-6000 |
| PCIe | Gen4 x16 |
| SSD | 2 TB NVMe, about 1.6 GB/s when reading experts |

| Software | |
|---|---|
| OS | Nobara Linux 44, kernel 7.2 |
| ROCm | 7.2.4 |
| Compilers | AMD clang 22.0.0git, GCC 16.1.1 |
| CMake / Python | 4.3.0 / 3.14.6 |

| Model | Qwen4 35B | Mistral 5 Nano | Qwen3.8 Flash Next |
|---|---|---|---|
| Quantization | MXFP4 | MXFP4 (Ultra pack) | MXFP4 |
| File size | 42.0 GB | 50.7 GB | 126.8 GB |
| Engine | `strata` (`q4_lite`) | `ncx` | `strata` (`flash_next`) |
| Drafting | MTP | DMTP5 | MTP |

### Settings used

**Qwen4 35B**: `--kv q4_0 --kv-resident 32768 --spec 4 --mtp --adapt-async 1 --pcie-frac 0 --vram-reserve-mib 1536`, with `STRATA_HC_Q8=1`, `STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_MXFP4=1`, `STRATA_EXPDEC=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_ADMIT_FAIR=1`, `STRATA_ROUTE_WIN=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_SELECT_ALT_MIN_TOKENS=1`, `STRATA_PA_FAST=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_KV_GROW=0`. VRAM at 1380 MHz.

**Mistral 5 Nano**: `--ctx 262144 --vram-reserve-mib 1024 --spec 1 --parallel 4` and the [`perf.conf`](#champion-production-config-perfconf) below.

**Qwen3.8 Flash Next**: `--kv q4_0 --kv-resident 32768 --spec 4 --spec-min-p 0.5 --mtp --adapt-every 8 --adapt-decay 0.85 --adapt-swaps 256 --adapt-async 1 --vram-reserve-mib 1536`, and for a PC with 64 GB RAM:

```sh
--resident-budget-gib 50 --prefill auto:8192
STRATA_UNBUFFERED_LOAD=1 STRATA_LEND_RESERVE=100
STRATA_PREFILL_LAYER_MAJOR=1 STRATA_LM_HIP=1 STRATA_PREFILL_LM_TOKENS=32768
STRATA_PREFILL_STREAM_MIN=8800
```

Use `--resident-budget-gib 48` with less free RAM or for several requests at once. `STRATA_UNBUFFERED_LOAD=1` keeps the SSD reads out of the page cache; without it the GPU paused for up to 29 s in our runs. Experts also use the K/V RAM that a conversation has not reached yet, which makes short prompts faster (`STRATA_KV_RAM_SHARE=0` turns this off).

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

## NemoChonk-Nano-95B-A7B (Mistral 5 Nano): which model to download

Download the **Ultra** pack, **`NemoChonk-Nano-95B-A7B-Ultra.strata`**, from [strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). It is an MXFP4 quantization: the experts are 4-bit MXFP4, the other weights 8-bit and BF16. The Mistral 5 Nano numbers in this README use it.

| File | Size | Needed |
|---|---:|---|
| [`NemoChonk-Nano-95B-A7B-Ultra.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-Ultra.strata) | 50.70 GB | yes, the model |
| [`NemoChonk-Nano-95B-A7B-DMTP5.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-DMTP5.strata) | 1.08 GB | for speculative decoding (MTP), used in the results above |
| [`NemoChonk-Nano-95B-A7B-Vision.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-Vision.strata) | 1.74 GB | only for image input |
| [`tokenizer/`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/main/tokenizer) | 56 MB | yes |

```sh
hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata \
  --include "*-Ultra.strata" "*-DMTP5.strata" "*-Vision.strata" "tokenizer/*" \
  --local-dir models/nemochonk
```

## NemoChonk-Nano-95B-A7B: engine notes

Mistral 5 NemoChonk support (upstream `strata-nemochonk` engine, PR #10138) merged into this fork on `feat/mistral5-nemochonk-nano` (PR #1), including the fork's ncx engine work, mixed-batch serve slots and KV quantization (`bf16|q8_0|q4_0`). Three silent-launch bugs found during bring-up are fixed since `v0.7.9`: the gfx12 WMMA indexer scorer was never dispatched on HIP (`__GFX12__` is a device-pass-only macro in a host function) and had two indexing bugs; the fused GDP WY gram kernel exceeded the gfx1201 LDS limit (and computed the transposed gram); the HIP grouped-expert kernels exceeded LDS and only computed the first 16 pairs per work item. `v0.7.10` restores 56-pair weight reuse on HIP within the LDS budget — B fragments decoded once per k-tile and reused across four register-held pair-tiles, activations read from global memory — and turns GDP WY off on RDNA4 (re-measured at 3.06 ms/token vs ~0.05 for the recurrence once the kernels actually launch). `nc_unit_test` is fully green (62 checks).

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

## Agent clients

Connecting an agent harness (OpenCode, DSH, Codex, or any OpenAI-/Anthropic-/
Responses-compatible client)? See [Configuring Agent Clients](docs/AGENT_CLIENTS.md):
endpoint and auth, thinking controls, model-card sampling presets, repeated-history
washing, and copy-paste client configurations that avoid the settings that make
non-thinking models loop.

---

## NemoChonk-Nano-95B-A7B — RX 9070 16 GB (`gfx1201`, `v0.7.13`)

Lossless `ncx` prefill/decode optimization milestone on Nobara Linux (RX 9070 16 GB, ROCm 7.2.4 / AMD clang 22.0.0git, `DMTP5` + `Vision` on CPU).

### Key Optimizations (`v0.7.13`)
- **Lossless INT8 WMMA grouped experts (`NCX_GRP_I8=3`)**: `v_wmma_i32_16x16x16_iu8` across `DC_MX` / `DC_E8P` / `DC_S3`, 128-K pure `i32` accumulation for `DC_E8P`/`DC_S3`, 2 KiB `s_e8p[256]` resident in LDS with single scale load per 128-K step, and MLP load split (`0` register spills, `167 VGPR`).
- **Per-token W1 activation deduplication**: `k_tok_act8_i8_prep` quantizes + FWHT-128 rotates each unique token once instead of `~10×` per pair (`flags=3` on 100% of `Compact.strata` experts).
- **Compact WY recurrence (`NCX_WY_B16=1`, `NCX_FORCE_WY=1`)**: `GdpWyB16` (3.07× smaller than `GdpWyBlock`), fused BF16 WMMA `k_gdp_wy_b16_gfwu`, warp-local `d_gdp_wy_invert_warp<1|2|4|8>`, and `hh_outer` indexing fix in `k_gdp_wy_b16_prepare` (`GGUF T=77` `out_cos 0.103 → 0.9999896`).
- **2D-parallel `conv1d` prefill**: `k_gdp_conv1d_silu_qkv_2d` + race-free state update (`g_conv`: `0.024 → 0.011 ms/tok`, **2.18×**).
- **KV resident + `pp_begin` chunk upgrade (`NCX_KV_RESIDENT=131072`, beginner default)**: keeps 8 DSA layers resident in VRAM with pinned-mapped host overflow; fixed `pp_begin` to re-borrow a larger chunk when a bigger prompt arrives after a shorter prefill-only request.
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
Environment="NCX_KV_RESIDENT=131072"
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

On RDNA4 (RX 9070 / gfx1201) these values are now the built-in defaults
(`arch_champion_defaults` in `ncx_arch.hpp`, applied at engine startup for
unset variables), so a fresh deploy reaches the champion numbers with no
environment setup; an explicit env var still wins, and
`NCX_CHAMPION_DEFAULTS=0` opts out. Other architectures keep needing the
drop-in above.
