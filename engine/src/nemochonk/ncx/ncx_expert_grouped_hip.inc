// ncx_expert_grouped_hip.inc - AMD (RDNA3 / RDNA3.5 / RDNA4) prefill experts on f16 WMMA, grouped by expert (sp-hip lane). Included by ncx_expert_grouped.inc.
//
// The same plan as the TF32 mma.sync kernels (k_group_pairs sorts the pairs of a chunk by expert into work items of up to 16 pairs of ONE expert): one weight decode per
// expert and token group instead of one per (token, expert) pair. A 16-token activation tile is the A matrix (M = 16), 16 decoded weight rows are the B matrix, the
// result is the 16 x 16 float accumulator of v_wmma_f32_16x16x16_f16 (f16 inputs, f32 accumulation; weights = decoded value x scale rounded to f16, activations rounded to
// f16: 11 mantissa bits against TF32's 10).
//   gfx12 (RDNA4): A / B fragments are 8 halves per lane: lane l holds row (A) / column (B) l % 16 and k = 8 * (l / 16) .. +7; C: 8 floats, token m = 8 * (l / 16) + i, column l % 16.
//   gfx11 (RDNA3, 3.5): A / B fragments are 16 halves per lane (lanes 16..31 repeat lanes 0..15), k = 0..15; C: token m = 2 * i + l / 16, column l % 16 (checked on the RX 7900 XT).
// A lane's 8 consecutive k of a tile are exactly one codec chunk (8 weights of a 256-weight superblock): tile t of a superblock covers chunks 2t and 2t+1, gfx12 lane half h takes
// chunk 2t + h, gfx11 lanes take both. Weights of 64 / 32 consecutive k share one scale, so the scale is applied at decode time (no int accumulators to rescale).
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HAVE_WMMA 1
typedef _Float16 ncx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncx_h16 __attribute__((ext_vector_type(16)));
typedef float ncx_f8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef ncx_h8 ncx_frag;
constexpr int NCX_CPT = 1;  // codec chunks a lane supplies per 16 x 16 tile
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncx_h16 ncx_frag;
constexpr int NCX_CPT = 2;
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 2 * i + h; }
#endif
#endif

constexpr int NCX_WXS1 = 768 + 8;    // halves per activation row in shared memory (w1); 16-byte aligned rows, shifted banks
constexpr int NCX_WXS2 = 1024 + 8;   // w2: one 1024-wide tile of the 4096 activations

// one 16 x 16 tile of one lane: A fragment from the shared tile (row m, k0 + ...), B fragment from the chunk(s) the lane decoded
#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a(const _Float16* xs, int stride, int m, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0), hi = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
__device__ __forceinline__ void ncx_pack8(ncx_frag& b, int off, const float (&w)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[off + j] = (_Float16)w[j];
}
#endif

// MXFP4 packed decode: nibbles -> fp16 fragment words directly. The UE8M0 scale is a power of
// two, so scaling is an exponent add (flush-to-zero below the fp16 subnormal range, clamp to
// inf above it -- the affected weights are negligible either way). Other codes keep the
// float sb_decode8 + pack path.
#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ void sb_decode8_frag(int code, const SbRaw& r, ncx_frag& frag, int off) {
#if defined(NCX_HAVE_WMMA)
    if (code == DC_MX) {
        const uint32_t eb = __float_as_uint(r.eff);
        const int kexp = (int)((eb >> 23) & 0xffu) - 127;
        const bool zero = (r.eff == 0.f);
        uint32_t* fw = reinterpret_cast<uint32_t*>(&frag);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (r.a >> (8 * j)) & 0xffu;
            uint32_t p = 0;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint32_t nib = (s == 0) ? (byte & 15u) : (byte >> 4);
                const uint32_t e = (nib >> 1) & 3u, m = nib & 1u;
                uint32_t bits = ((nib & 8u) << 12) | ((14u + e) << 10) | (m << 9);
                const int ex = (int)(14u + e) + kexp;
                if (((e | m) == 0) || zero || ex <= 0) {
                    bits = 0;
                } else if (ex > 30) {
                    bits = (bits & 0x8000u) | (31u << 10);
                } else {
                    bits = (bits & 0x83ffu) | ((uint32_t)ex << 10);
                }
                p |= bits << (16 * s);
            }
            fw[(off >> 1) + j] = p;
        }
    } else {
        float w[8];
        sb_decode8(code, r, w);
        ncx_pack8(frag, off, w);
    }
#else
    (void)code; (void)r; (void)frag; (void)off;
#endif
}
#endif  // NCX_HAVE_WMMA (sb_decode8_frag)

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p) for the pairs of one expert; grid (4096 / 128, work items), 256 threads (8 warps x 16 weight rows)
__global__ void __launch_bounds__(256, 2) k_expert_w1_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) _Float16 xs_w1[];  // dynamic: NCX_GPC_EFF=16 rows (24.8 KiB) fits the gfx12 64 KiB LDS
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    if (warp < COLS / 128) {  // warp w owns latent chunk w of every token row
        for (int q = 0; q < NCX_GPC_EFF; ++q) {  // items are capped at NCX_GPC_EFF pairs on HIP (see grouped.inc)
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            _Float16* xp = &xs_w1[q * NCX_WXS1 + warp * 128 + lane * 4];
            xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        #pragma unroll 1
        for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                ncx_frag b;
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c1, rr[t * NCX_CPT + u], b, 8 * u); }
                const ncx_frag a = ncx_load_a(xs_w1, NCX_WXS1, n, sbi * 256 + kg * 128 + 16 * t, hh);
                c = ncx_wmma(a, b, c);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act; grid (768 / 128, work items), 256 threads; the 4096 activations go through shared memory in 4 tiles of 1024
__global__ void __launch_bounds__(256) k_expert_w2_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) _Float16 xs_w2[];  // dynamic: NCX_GPC_EFF=16 rows (33 KiB) fits the gfx12 64 KiB LDS
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC_EFF * 256; i += 256) {  // 16 rows x 256 float4
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            _Float16* xp = &xs_w2[q * NCX_WXS2 + c4 * 4];
            xp[0] = (_Float16)v.x; xp[1] = (_Float16)v.y; xp[2] = (_Float16)v.z; xp[3] = (_Float16)v.w;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            #pragma unroll 1
            for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    ncx_frag b;
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c2, rr[t * NCX_CPT + u], b, 8 * u); }
                    const ncx_frag a = ncx_load_a(xs_w2, NCX_WXS2, n, sl * 256 + kg * 128 + 16 * t, hh);
                    c = ncx_wmma(a, b, c);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

// ---- 56-pair grouped W1/W2: B fragments decoded ONCE per k-tile and reused across 4 pair-tiles
// of 16 rows held as register accumulators; activations come from global memory (act16 fp16 for
// W1, sc.a fp32 for W2), so there is no activation smem at all and NCX_GPC=56 items fit the
// gfx12 64 KiB LDS (the smem-staged 16-pair kernels above need 87/116 KiB at 56 rows). ----

// W1 activation prep in grouped order: fp16 copy of the pairs' z rows, FWHT128 applied where the
// target expert's w1 is fwht'd (flags&1) -- the transform the old smem staging did per row.
__global__ void __launch_bounds__(192) k_group_act16_prep(const ExpDesc* __restrict__ tab, const int* __restrict__ ids,
                                                          const int* __restrict__ order, const __nv_bfloat16* __restrict__ zb,
                                                          int K10, _Float16* __restrict__ act16) {
#if defined(NCX_HAVE_WMMA)
    const int p = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = order[p] / K10;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    if (tab[ids[order[p]]].flags & 1) warp_fwht128(v, lane);
    _Float16* xp = act16 + (size_t)p * 768 + warp * 128 + lane * 4;
    xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
#endif
}

#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a_g16(const _Float16* base, int arow, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(base + (size_t)arow * 768 + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(base + (size_t)arow * 768 + k0);
    const ncx_h8 hi = *reinterpret_cast<const ncx_h8*>(base + (size_t)arow * 768 + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
#endif  // NCX_HAVE_WMMA

// W1 (56-pair, smem-staged pair-tiles): B fragments for a k-tile are decoded once into registers
// and reused across the 4 pair-tiles; each pair-tile's activations are staged coalesced into smem
// (16 x 128 fp16 = 4 KiB) instead of scattered global fragment loads.
__global__ void __launch_bounds__(512, 1) k_expert_w1_w56(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const _Float16* __restrict__ act16, const uint8_t* __restrict__ e8p, int K10,
                                                          float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
                for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            ncx_frag bf[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c1, rr[t * NCX_CPT + u], bf[t], 8 * u); }
            }
            #pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                    const int srow = idx >> 4, sc4 = idx & 15;  // 16 rows x 128 cols as uint4s (8 halfs each)
                    const int arow = pt * 16 + srow;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (arow < cnt) v = *reinterpret_cast<const uint4*>(act16 + (size_t)(s0 + arow) * COLS + sbi * 256 + kg * 128 + sc4 * 8);
                    *reinterpret_cast<uint4*>(&xs[srow][sc4 * 8]) = v;
                }
                __syncthreads();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                    acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                }
                __syncthreads();
            }
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

// W2 (56-pair, smem-staged pair-tiles): same reuse structure; activations staged from the fp16
// act buffer (by pair id), 16 rows x 128 cols per stage.
__global__ void __launch_bounds__(512, 1) k_expert_w2_w56(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const _Float16* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
        for (int kt = 0; kt < COLS / 1024; ++kt) {
                for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
                        for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                ncx_frag bf[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c2, rr[t * NCX_CPT + u], bf[t], 8 * u); }
                }
                #pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        const int srow = idx >> 4, sc8 = idx & 15;  // 16 rows x 128 cols as uint4s (8 fp16 each)
                        const int arow = pt * 16 + srow;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (arow < cnt) v = *reinterpret_cast<const uint4*>(abuf + (size_t)order[s0 + arow] * COLS + kt * 1024 + sl * 256 + kg * 128 + sc8 * 8);
                        *reinterpret_cast<uint4*>(&xs[srow][sc8 * 8]) = v;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                        acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                    }
                    __syncthreads();
                }
            }
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

// ---- Staged-weight variants (NCX_GRP_STAGE=1): the quantized slab slice for a 256-row block
// is staged coalesced into smem once per sbi (word-swizzled by row to keep decode reads
// conflict-free; scales stay global), and B fragments decode from smem. Activations use the
// same register-prefetched pt staging as k_expert_w1_w56. MXFP4 experts only; other codes
// take the global-load decode path inside the same kernel. ----

__device__ __forceinline__ SbRaw sb_from_smem(const uint32_t* spl, const uint8_t* sc_row, int row_local, int chunk) {
    SbRaw r;
    r.a = spl[row_local * 32 + (chunk ^ (row_local & 31))];
    r.eff = ue8m0_f((int)sc_row[chunk >> 2]);
    r.b = r.c = 0;
    return r;
}

// W1 staged: h[p][r] = dot(row r of w1 (4096 x 768), act16_p); grid (4096 / 256, work items), 512 threads
__global__ void __launch_bounds__(512, 1) k_expert_w1_w56s(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                           const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                           const _Float16* __restrict__ act16, const uint8_t* __restrict__ e8p, int K10,
                                                           float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    __shared__ __align__(16) uint32_t spl[256][32];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const bool mx = (d.c1 == DC_MX);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int row_local = warp * 16 + n;
    const _Float16* act_item = act16 + (size_t)s0 * COLS;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        if (mx) {
            for (int u = threadIdx.x; u < 2048; u += blockDim.x) {
                const int r = u >> 3, w4 = u & 7;
                const uint4 v = *reinterpret_cast<const uint4*>(d.base + (size_t)(blockIdx.x * 256 + r) * (COLS >> 1) + sbi * 128 + w4 * 16);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) spl[r][(w4 * 4 + j) ^ (r & 31)] = src[j];
            }
            __syncthreads();
        }
        for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            ncx_frag bf[8];
            if (mx) {
                const uint8_t* sc_row = d.base + (size_t)ROWS * (COLS >> 1) + (size_t)row * (COLS >> 5) + sbi * 8;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) {
                        SbRaw r = sb_from_smem(&spl[0][0], sc_row, row_local, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u));
                        sb_decode8_frag(d.c1, r, bf[t], 8 * u);
                    }
                }
            } else {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c1, rr[t * NCX_CPT + u], bf[t], 8 * u); }
                }
            }
            {  // register-prefetched activation staging (pt+1 loads overlap pt WMMA)
                const int srow = threadIdx.x >> 4, sc4 = threadIdx.x & 15;
                const bool has_unit = threadIdx.x < 256;
                uint4 vcur = make_uint4(0u, 0u, 0u, 0u);
                if (has_unit && srow < cnt) vcur = *reinterpret_cast<const uint4*>(act16 + (size_t)(s0 + srow) * COLS + sbi * 256 + kg * 128 + sc4 * 8);
                if (has_unit) *reinterpret_cast<uint4*>(&xs[srow][sc4 * 8]) = vcur;
                __syncthreads();
                #pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    uint4 vnext = make_uint4(0u, 0u, 0u, 0u);
                    if (pt + 1 < 4 && has_unit && (pt + 1) * 16 + srow < cnt)
                        vnext = *reinterpret_cast<const uint4*>(act16 + (size_t)(s0 + (pt + 1) * 16 + srow) * COLS + sbi * 256 + kg * 128 + sc4 * 8);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                        acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                    }
                    __syncthreads();
                    if (pt + 1 < 4 && has_unit) *reinterpret_cast<uint4*>(&xs[srow][sc4 * 8]) = vnext;
                    __syncthreads();
                }
            }
            if (mx) __syncthreads();  // all warps done reading spl before next sbi restages it
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

// W2 staged: y[p][r] = dot(row r of w2 (768 x 4096), a16_p); grid (768 / 256, work items), 512 threads
__global__ void __launch_bounds__(512, 1) k_expert_w2_w56s(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                           const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                           const _Float16* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    __shared__ __align__(16) uint32_t spl[256][32];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const bool mx = (d.c2 == DC_MX);
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int row_local = warp * 16 + n;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            if (mx) {
                for (int u = threadIdx.x; u < 2048; u += blockDim.x) {
                    const int r = u >> 3, w4 = u & 7;
                    const uint4 v = *reinterpret_cast<const uint4*>(base + (size_t)(blockIdx.x * 256 + r) * (COLS >> 1) + sbi * 128 + w4 * 16);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) spl[r][(w4 * 4 + j) ^ (r & 31)] = src[j];
                }
                __syncthreads();
            }
            for (int kg = 0; kg < 2; ++kg) {
                ncx_frag bf[8];
                if (mx) {
                    const uint8_t* sc_row = base + (size_t)ROWS * (COLS >> 1) + (size_t)row * (COLS >> 5) + sbi * 8;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        #pragma unroll
                        for (int u = 0; u < NCX_CPT; ++u) {
                            SbRaw r = sb_from_smem(&spl[0][0], sc_row, row_local, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u));
                            sb_decode8_frag(d.c2, r, bf[t], 8 * u);
                        }
                    }
                } else {
                    SbRaw rr[8 * NCX_CPT];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        #pragma unroll
                        for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                    #pragma unroll
                    for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        #pragma unroll
                        for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c2, rr[t * NCX_CPT + u], bf[t], 8 * u); }
                    }
                }
                {  // register-prefetched activation staging
                    const int srow = threadIdx.x >> 4, sc8 = threadIdx.x & 15;
                    const bool has_unit = threadIdx.x < 256;
                    uint4 vcur = make_uint4(0u, 0u, 0u, 0u);
                    if (has_unit && srow < cnt) vcur = *reinterpret_cast<const uint4*>(abuf + (size_t)order[s0 + srow] * COLS + kt * 1024 + sl * 256 + kg * 128 + sc8 * 8);
                    if (has_unit) *reinterpret_cast<uint4*>(&xs[srow][sc8 * 8]) = vcur;
                    __syncthreads();
                    #pragma unroll
                    for (int pt = 0; pt < 4; ++pt) {
                        uint4 vnext = make_uint4(0u, 0u, 0u, 0u);
                        if (pt + 1 < 4 && has_unit && (pt + 1) * 16 + srow < cnt)
                            vnext = *reinterpret_cast<const uint4*>(abuf + (size_t)order[s0 + (pt + 1) * 16 + srow] * COLS + kt * 1024 + sl * 256 + kg * 128 + sc8 * 8);
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                            acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                        }
                        __syncthreads();
                        if (pt + 1 < 4 && has_unit) *reinterpret_cast<uint4*>(&xs[srow][sc8 * 8]) = vnext;
                        __syncthreads();
                    }
                }
                if (mx) __syncthreads();  // done reading spl before next sl restages it
            }
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}


// ---- Persistent variants (NCX_GRP_PERSIST=1): same bodies, (item x row-block) work units pulled from a global atomic queue by a fixed grid of blocks. ----
// W1 (56-pair, smem-staged pair-tiles): B fragments for a k-tile are decoded once into registers
// and reused across the 4 pair-tiles; each pair-tile's activations are staged coalesced into smem
// (16 x 128 fp16 = 4 KiB) instead of scattered global fragment loads.
__global__ void __launch_bounds__(512, 1) k_expert_w1_w56p(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const _Float16* __restrict__ act16, const uint8_t* __restrict__ e8p, int K10,
                                                          float* __restrict__ h, int* __restrict__ counter) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    __shared__ int s_w;
    for (;;) {
        if (threadIdx.x == 0) s_w = atomicAdd(counter, 1);
        __syncthreads();
        const int w_unit = s_w;
        const int it = w_unit / 16;
        if (it >= *ng) return;
        const int rb = w_unit - it * 16;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = rb * 256 + warp * 16;
    const int row = r0 + n;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
                for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            ncx_frag bf[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c1, rr[t * NCX_CPT + u], bf[t], 8 * u); }
            }
            #pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                    const int srow = idx >> 4, sc4 = idx & 15;  // 16 rows x 128 cols as uint4s (8 halfs each)
                    const int arow = pt * 16 + srow;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (arow < cnt) v = *reinterpret_cast<const uint4*>(act16 + (size_t)(s0 + arow) * COLS + sbi * 256 + kg * 128 + sc4 * 8);
                    *reinterpret_cast<uint4*>(&xs[srow][sc4 * 8]) = v;
                }
                __syncthreads();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                    acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                }
                __syncthreads();
            }
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
    __syncthreads();
    }  // persistent work-unit loop
#endif
}


// W2 (56-pair, smem-staged pair-tiles): same reuse structure; activations staged from the fp16
// act buffer (by pair id), 16 rows x 128 cols per stage.
__global__ void __launch_bounds__(512, 1) k_expert_w2_w56p(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const _Float16* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y, int* __restrict__ counter) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[16][XST];
    __shared__ int s_w;
    for (;;) {
        if (threadIdx.x == 0) s_w = atomicAdd(counter, 1);
        __syncthreads();
        const int w_unit = s_w;
        const int it = w_unit / 3;
        if (it >= *ng) return;
        const int rb = w_unit - it * 3;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = rb * 256 + warp * 16;
    const int row = r0 + n;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;
        for (int kt = 0; kt < COLS / 1024; ++kt) {
                for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
                        for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                ncx_frag bf[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { sb_decode8_frag(d.c2, rr[t * NCX_CPT + u], bf[t], 8 * u); }
                }
                #pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        const int srow = idx >> 4, sc8 = idx & 15;  // 16 rows x 128 cols as uint4s (8 fp16 each)
                        const int arow = pt * 16 + srow;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (arow < cnt) v = *reinterpret_cast<const uint4*>(abuf + (size_t)order[s0 + arow] * COLS + kt * 1024 + sl * 256 + kg * 128 + sc8 * 8);
                        *reinterpret_cast<uint4*>(&xs[srow][sc8 * 8]) = v;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const ncx_frag a = ncx_load_a(&xs[0][0], XST, n, 16 * t, hh);
                        acc[pt] = ncx_wmma(a, bf[t], acc[pt]);
                    }
                    __syncthreads();
                }
            }
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
    __syncthreads();
    }  // persistent work-unit loop
#endif
}


// act output in fp16 (same math as k_expert_act, including the flags&2 FWHT128): the grouped
// W2 reads activations from global memory, so fp16 halves that traffic vs the fp32 sc.a buffer.
__global__ void __launch_bounds__(128) k_expert_act16(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                                      const float* __restrict__ h, float clamp_scale, _Float16* __restrict__ a) {
    __shared__ float s[128];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int tid = threadIdx.x;
    const bool fw = (tab[ids[p]].flags & 2) != 0;
    const int cb = blockIdx.x * 128;
    float v = act_relu2(h[(size_t)p * 4096 + cb + tid], clamp_scale);
    if (fw) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
        __syncthreads();
    }
    a[(size_t)p * 4096 + cb + tid] = (_Float16)v;
}

// ---- INT8 dp4a grouped W1 (HIP port of ncx_expert_grouped_i8.inc's k_i8_w1 math) ----
// Weights decode to exact int8 (i8_dec), activations are the k_zq-quantized planes
// (hi*256+lo per 128-block, per-token scales), dots run on sudot4 (v_sdot4_i32_i8).
// Layout mirrors i8_sb's accumulator structure so scale chaining matches the CUDA path.
namespace ncx_i8d {
__device__ __forceinline__ void q128_hip(const float (&v)[4], float& scale, uint32_t& wh, uint32_t& wl) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    scale = m > 0.f ? m * (1.0f / 32512.0f) : 1.0f;
    const float inv = m > 0.f ? 32512.0f / m : 0.f;
    wh = 0; wl = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-32512, min(32512, q));
        const int hi = (q + 128) >> 8;
        const int lo = q - hi * 256;
        wh |= (uint32_t)(hi & 255) << (8 * i);
        wl |= (uint32_t)(lo & 255) << (8 * i);
    }
}
__device__ __forceinline__ void init_s3_lut_hip(uint32_t* lut) {
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        uint32_t w = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = ((i >> (2 * k)) & 3) + 4 * ((i >> (8 + k)) & 1);
            w |= (uint32_t)((2 * q - 7) & 255) << (8 * k);
        }
        lut[i] = w;
    }
}
template <int C>
__device__ __forceinline__ void i8_dec_hip(const SbRaw& r, const uint32_t* lut, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == DC_MX) {
        w0 = (uint32_t)e2m1x2_4(r.a);
        w1 = (uint32_t)e2m1x2_4(r.a >> 16);
    } else if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = lut[(r.a & 0xFFu) | ((r.b & 0xFu) << 8)];
        w1 = lut[((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8)];
    }
}
template <int C>
__device__ __forceinline__ float i8_wscale_hip(const SbRaw& r) { return C == DC_E8P ? r.eff : 0.5f * r.eff; }
__device__ __forceinline__ int sdot4_hip(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);  // signed x signed dot4 (gfx11/gfx12 form, cf. hip_compat/intrinsics.hpp)
#else
    return c;
#endif
}

template <int C, int NT>
__device__ __forceinline__ void i8_sb_dp(const uint8_t* __restrict__ base, int rows, int K, int row0, int sbi, int g, int t, const uint32_t* lut,
                                         const uint8_t* e8p, const int8_t* xh, const int8_t* xl, int xs, int kloc, const float* xsc, int sblk, int ntl,
                                         float (&acc)[NT][4]) {
    SbRaw ra[8], rb[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sb_load1(C, base, rows, K, row0, sbi, t + 4 * r, ra[r]);
        sb_load1(C, base, rows, K, row0 + 8, sbi, t + 4 * r, rb[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) { sb_load2(C, ra[r], e8p); sb_load2(C, rb[r], e8p); }
    float blk[NT][4];
    int ch[NT][4], cl[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n) for (int j = 0; j < 4; ++j) { blk[n][j] = 0.f; ch[n][j] = 0; cl[n][j] = 0; }
    constexpr bool GRP2 = C != DC_MX;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint32_t wa0, wa1, wb0, wb1;
        i8_dec_hip<C>(ra[r], lut, wa0, wa1);
        i8_dec_hip<C>(rb[r], lut, wb0, wb1);
        const bool first = !GRP2 || (r & 1) == 0;
        const bool last = !GRP2 || (r & 1) == 1;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n < ntl) {
                const int off0 = (n * 8 + 2 * t) * xs + kloc + 32 * r + 8 * t;
                const int off1 = off0 + xs;
                if (first) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { ch[n][j] = 0; cl[n][j] = 0; }
                }
                const int2 bh0 = *reinterpret_cast<const int2*>(xh + off0);
                const int2 bh1 = *reinterpret_cast<const int2*>(xh + off1);
                const int2 bl0 = *reinterpret_cast<const int2*>(xl + off0);
                const int2 bl1 = *reinterpret_cast<const int2*>(xl + off1);
                ch[n][0] = sdot4_hip((int)wa0, bh0.x, ch[n][0]);
                ch[n][0] = sdot4_hip((int)wa1, bh0.y, ch[n][0]);
                ch[n][1] = sdot4_hip((int)wa0, bh1.x, ch[n][1]);
                ch[n][1] = sdot4_hip((int)wa1, bh1.y, ch[n][1]);
                ch[n][2] = sdot4_hip((int)wb0, bh0.x, ch[n][2]);
                ch[n][2] = sdot4_hip((int)wb1, bh0.y, ch[n][2]);
                ch[n][3] = sdot4_hip((int)wb0, bh1.x, ch[n][3]);
                ch[n][3] = sdot4_hip((int)wb1, bh1.y, ch[n][3]);
                cl[n][0] = sdot4_hip((int)wa0, bl0.x, cl[n][0]);
                cl[n][0] = sdot4_hip((int)wa1, bl0.y, cl[n][0]);
                cl[n][1] = sdot4_hip((int)wa0, bl1.x, cl[n][1]);
                cl[n][1] = sdot4_hip((int)wa1, bl1.y, cl[n][1]);
                cl[n][2] = sdot4_hip((int)wb0, bl0.x, cl[n][2]);
                cl[n][2] = sdot4_hip((int)wb1, bl0.y, cl[n][2]);
                cl[n][3] = sdot4_hip((int)wb0, bl1.x, cl[n][3]);
                cl[n][3] = sdot4_hip((int)wb1, bl1.y, cl[n][3]);
                if (last) {
                    const float fa = i8_wscale_hip<C>(ra[r]), fb = i8_wscale_hip<C>(rb[r]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int iv = ch[n][j] * 256 + cl[n][j];
                        blk[n][j] = fmaf((float)iv, j < 2 ? fa : fb, blk[n][j]);
                    }
                }
            }
        }
        if ((r & 3) == 3) {
            const int b = sblk + (r >> 2);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const float s0 = xsc[(n * 8 + 2 * t) * 8 + b], s1 = xsc[(n * 8 + 2 * t + 1) * 8 + b];
                    acc[n][0] = fmaf(blk[n][0], s0, acc[n][0]);
                    acc[n][1] = fmaf(blk[n][1], s1, acc[n][1]);
                    acc[n][2] = fmaf(blk[n][2], s0, acc[n][2]);
                    acc[n][3] = fmaf(blk[n][3], s1, acc[n][3]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) blk[n][j] = 0.f;
            }
        }
    }
}

constexpr int NCX_I8_XS1 = 768 + 32;

template <int NT>
__global__ void __launch_bounds__(256) k_i8_w1_dp(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                 const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ zq, const float* __restrict__ zs,
                                                 const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int ROWS = 4096, COLS = 768, PLANE = (8 * NT) * NCX_I8_XS1;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm1_dp[];
    __shared__ __align__(16) uint32_t lut_dp[4096];
    int8_t* xh = sm1_dp;
    int8_t* xl = sm1_dp + PLANE;
    float* xsc = reinterpret_cast<float*>(sm1_dp + 2 * PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (d.c1 == DC_S3) init_s3_lut_hip(lut_dp);
    {
        const int var = d.flags & 1;
        for (int i = threadIdx.x; i < (8 * NT) * 48; i += 256) {
            const int q = i / 48, c16 = i - q * 48;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* zp = zq + ((size_t)(order[s0 + q] / K10) * 2 + var) * 1536 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(zp);
                vl = *reinterpret_cast<const uint4*>(zp + 768);
            }
            *reinterpret_cast<uint4*>(xh + q * NCX_I8_XS1 + c16 * 16) = vh;
            *reinterpret_cast<uint4*>(xl + q * NCX_I8_XS1 + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[q * 8 + j] = q < cnt ? zs[((size_t)(order[s0 + q] / K10) * 2 + var) * 8 + j] : 1.0f;
        }
    }
    __syncthreads();
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.f;
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        if (d.c1 == DC_MX) i8_sb_dp<DC_MX, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut_dp, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else if (d.c1 == DC_E8P) i8_sb_dp<DC_E8P, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut_dp, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else i8_sb_dp<DC_S3, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut_dp, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * t + (j & 1);
            if (q < cnt) h[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
#endif
}

__global__ void __launch_bounds__(192) k_zq_hip(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v0[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v0[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int var = 0; var < 2; ++var) {
        float v[4] = {v0[0], v0[1], v0[2], v0[3]};
        if (var) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        q128_hip(v, sc, wh, wl);
        int8_t* o = zq + ((size_t)tok * 2 + var) * 1536;
        *reinterpret_cast<uint32_t*>(o + warp * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(o + 768 + warp * 128 + lane * 4) = wl;
        if (lane == 0) zs[((size_t)tok * 2 + var) * 8 + warp] = sc;
    }
#endif
}

int8_t* g_zq_dp = nullptr;
float* g_zs_dp = nullptr;
int g_zq_dp_cap = 0;

inline void launch_i8_w1_dp(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s,
                            const int* wl_c, const int* ng, const __nv_bfloat16* z, const uint8_t* e8p,
                            int K10, float* h, int need2, int T, cudaStream_t st) {
    constexpr int NT = NCX_GPC_EFF / 8;  // items are capped at NCX_GPC_EFF pairs on HIP (64 KiB LDS)
    const size_t smem1 = (size_t)(8 * NT) * NCX_I8_XS1 * 2 + (8 * NT) * 8 * sizeof(float) + 4096 * sizeof(uint32_t);
    static bool attr_set = false;
    if (!attr_set) {
        attr_set = true;
        cudaFuncSetAttribute(k_i8_w1_dp<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
    }
    if (T > g_zq_dp_cap) {
        if (g_zq_dp) { cudaFree(g_zq_dp); cudaFree(g_zs_dp); }
        g_zq_dp_cap = std::max(T, 1024);
        if (cudaMalloc(&g_zq_dp, (size_t)g_zq_dp_cap * 3072) != cudaSuccess || cudaMalloc(&g_zs_dp, (size_t)g_zq_dp_cap * 64) != cudaSuccess) {
            std::fprintf(stderr, "ncx: i8dp latent scratch alloc failed\n");
            std::abort();
        }
    }
    k_zq_hip<<<T, 192, 0, st>>>(z, g_zq_dp, g_zs_dp);
    k_i8_w1_dp<NT><<<dim3(4096 / 128, need2), 256, smem1, st>>>(tab, order, wl_e, wl_s, wl_c, ng, g_zq_dp, g_zs_dp, e8p, K10, h);
    if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "ncx: i8dp W1 launch failed (smem %zu B over device limit)\n", smem1); std::abort(); }
}
}  // namespace ncx_i8d
