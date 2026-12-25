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

// ---- Double-buffered full-tile activation staging variants (NCX_GRP_DB=1):
// Stages all 64 rows x 128 fp16 (17.4 KiB) in LDS double-buffered (34.8 KiB < 64 KiB gfx12 LDS),
// so ALL 512 threads load 2 uint4s each (zero idle threads), __syncthreads() drops from 8 -> 1
// per kg pass, next-step activation global loads overlap with current weight decode + 32 WMMAs,
// and decoding one bf tile at a time (t outer, pt inner) cuts live weight VGPRs from 64 -> 8.
__global__ void __launch_bounds__(512, 1) k_expert_w1_w56db(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                            const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                            const _Float16* __restrict__ act16, const uint8_t* __restrict__ e8p, int K10,
                                                            float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = (COLS / 256) * 2;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[2][64][XST];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int idx0 = threadIdx.x, idx1 = threadIdx.x + 512;
    const int arow0 = idx0 >> 4, sc0 = (idx0 & 15) * 8;
    const int arow1 = idx1 >> 4, sc1 = (idx1 & 15) * 8;
    const bool valid0 = (arow0 < cnt);
    const bool valid1 = (arow1 < cnt);
    const _Float16* ap0 = act16 + (size_t)(s0 + (valid0 ? arow0 : 0)) * COLS + sc0;
    const _Float16* ap1 = act16 + (size_t)(s0 + (valid1 ? arow1 : 0)) * COLS + sc1;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;

    // Prologue: stage step 0 into xs[0]
    {
        uint4 v0 = valid0 ? *reinterpret_cast<const uint4*>(ap0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = valid1 ? *reinterpret_cast<const uint4*>(ap1) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow0][sc0]) = v0;
        *reinterpret_cast<uint4*>(&xs[0][arow1][sc1]) = v1;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        // Issue global activation loads for next step before weight decode + WMMAs
        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
        if (step + 1 < NSTEP) {
            const int nk = (step + 1) * 128;
            if (valid0) nx0 = *reinterpret_cast<const uint4*>(ap0 + nk);
            if (valid1) nx1 = *reinterpret_cast<const uint4*>(ap1 + nk);
        }
        SbRaw rr[8 * NCX_CPT];
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            #pragma unroll
            for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
        #pragma unroll
        for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            ncx_frag bf;
            #pragma unroll
            for (int u = 0; u < NCX_CPT; ++u) sb_decode8_frag(d.c1, rr[t * NCX_CPT + u], bf, 8 * u);
            {
                const ncx_frag a0 = ncx_load_a(&xs[cur][0][0], XST, n, 16 * t, hh);
                acc[0] = ncx_wmma(a0, bf, acc[0]);
            }
            if (cnt > 16) {
                const ncx_frag a1 = ncx_load_a(&xs[cur][16][0], XST, n, 16 * t, hh);
                acc[1] = ncx_wmma(a1, bf, acc[1]);
            }
            if (cnt > 32) {
                const ncx_frag a2 = ncx_load_a(&xs[cur][32][0], XST, n, 16 * t, hh);
                acc[2] = ncx_wmma(a2, bf, acc[2]);
            }
            if (cnt > 48) {
                const ncx_frag a3 = ncx_load_a(&xs[cur][48][0], XST, n, 16 * t, hh);
                acc[3] = ncx_wmma(a3, bf, acc[3]);
            }
        }
        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow0][sc0]) = nx0;
            *reinterpret_cast<uint4*>(&xs[nxt][arow1][sc1]) = nx1;
            __syncthreads();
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

__global__ void __launch_bounds__(512, 1) k_expert_w2_w56db(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                            const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                            const _Float16* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = (COLS / 256) * 2;
    constexpr int XST = 136;
    __shared__ __align__(16) _Float16 xs[2][64][XST];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int idx0 = threadIdx.x, idx1 = threadIdx.x + 512;
    const int arow0 = idx0 >> 4, sc0 = (idx0 & 15) * 8;
    const int arow1 = idx1 >> 4, sc1 = (idx1 & 15) * 8;
    const bool valid0 = (arow0 < cnt);
    const bool valid1 = (arow1 < cnt);
    const int ord0 = valid0 ? order[s0 + arow0] : 0;
    const int ord1 = valid1 ? order[s0 + arow1] : 0;
    const _Float16* ap0 = abuf + (size_t)ord0 * COLS + sc0;
    const _Float16* ap1 = abuf + (size_t)ord1 * COLS + sc1;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = 0.f;

    // Prologue: stage step 0 into xs[0]
    {
        uint4 v0 = valid0 ? *reinterpret_cast<const uint4*>(ap0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = valid1 ? *reinterpret_cast<const uint4*>(ap1) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow0][sc0]) = v0;
        *reinterpret_cast<uint4*>(&xs[0][arow1][sc1]) = v1;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        // Issue global activation loads for next step before weight decode + WMMAs
        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
        if (step + 1 < NSTEP) {
            const int nk = (step + 1) * 128;
            if (valid0) nx0 = *reinterpret_cast<const uint4*>(ap0 + nk);
            if (valid1) nx1 = *reinterpret_cast<const uint4*>(ap1 + nk);
        }
        SbRaw rr[8 * NCX_CPT];
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            #pragma unroll
            for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
        #pragma unroll
        for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            ncx_frag bf;
            #pragma unroll
            for (int u = 0; u < NCX_CPT; ++u) sb_decode8_frag(d.c2, rr[t * NCX_CPT + u], bf, 8 * u);
            {
                const ncx_frag a0 = ncx_load_a(&xs[cur][0][0], XST, n, 16 * t, hh);
                acc[0] = ncx_wmma(a0, bf, acc[0]);
            }
            if (cnt > 16) {
                const ncx_frag a1 = ncx_load_a(&xs[cur][16][0], XST, n, 16 * t, hh);
                acc[1] = ncx_wmma(a1, bf, acc[1]);
            }
            if (cnt > 32) {
                const ncx_frag a2 = ncx_load_a(&xs[cur][32][0], XST, n, 16 * t, hh);
                acc[2] = ncx_wmma(a2, bf, acc[2]);
            }
            if (cnt > 48) {
                const ncx_frag a3 = ncx_load_a(&xs[cur][48][0], XST, n, 16 * t, hh);
                acc[3] = ncx_wmma(a3, bf, acc[3]);
            }
        }
        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow0][sc0]) = nx0;
            *reinterpret_cast<uint4*>(&xs[nxt][arow1][sc1]) = nx1;
            __syncthreads();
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

// ---- gfx1201 FP8 E4M3FN WMMA grouped experts (NCX_GRP_FP8=1):
// Uses native __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 (2x throughput vs f16 WMMA).
// MXFP4 (E2M1) nibbles convert EXACTLY (zero rounding error) to OCP FP8 E4M3FN via LUT.
// Activation staging xs[2][64][144] shrinks from 34.8 KiB -> 18.4 KiB (512 threads x 1 uint4 each),
// and W2 indirect gather buffer abuf8 shrinks by 2x vs abuf16.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
typedef int32_t ncx_fp8_v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ ncx_f8 ncx_wmma_fp8(const ncx_fp8_v2i& a, const ncx_fp8_v2i& b, const ncx_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
#endif

__device__ __forceinline__ uint8_t f_to_e4m3fn_dev(float x) {
    if (x == 0.0f) return 0u;
    const uint32_t s = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    const uint32_t bits = __float_as_uint(ax);
    const int exp = (int)((bits >> 23) & 0xffu) - 127 + 7;
    if (exp <= 0) {
        int man = (int)__float2int_rn(ax * 512.0f);  // 2^9
        if (man > 7) man = 7;
        return (uint8_t)(s | (uint32_t)man);
    }
    if (exp > 15) return (uint8_t)(s | 0x7eu);
    int man = (int)((bits >> 20) & 7u);
    const uint32_t rem = bits & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1))) {
        man++;
        if (man == 8) {
            man = 0;
            const int exp2 = exp + 1;
            if (exp2 > 15) return (uint8_t)(s | 0x7eu);
            return (uint8_t)(s | (uint32_t)(exp2 << 3));
        }
    }
    if (exp == 15 && man == 7) man = 6;
    return (uint8_t)(s | (uint32_t)((exp << 3) | man));
}

__device__ __forceinline__ uint32_t mxfp4_to_e4m3_4(uint32_t nib4) {
    // E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> exact OCP E4M3FN bytes
    const uint8_t lut[8] = {0x00u, 0x30u, 0x38u, 0x3cu, 0x40u, 0x44u, 0x48u, 0x4cu};
    uint32_t o = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = (nib4 >> (4 * i)) & 15u;
        o |= ((uint32_t)lut[nib & 7u] | ((nib & 8u) << 4)) << (8 * i);
    }
    return o;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ void sb_decode8_fp8(int code, const SbRaw& r, ncx_fp8_v2i& b, float& eff_out) {
    if (code == DC_MX) {
        b[0] = (int32_t)mxfp4_to_e4m3_4(r.a & 0xffffu);
        b[1] = (int32_t)mxfp4_to_e4m3_4(r.a >> 16);
        eff_out = r.eff;
    } else {
        float w[8];
        sb_decode8(code, r, w);
        float am = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(w[j]));
        const float sc = (am > 0.f) ? (am * (1.0f / 448.0f)) : 0.f;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0 |= (uint32_t)f_to_e4m3fn_dev(w[j] * inv) << (8 * j);
            p1 |= (uint32_t)f_to_e4m3fn_dev(w[4 + j] * inv) << (8 * j);
        }
        b[0] = (int32_t)p0;
        b[1] = (int32_t)p1;
        eff_out = sc;
    }
}
#endif

// W1 activation prep in grouped order -> FP8 E4M3FN + 1 float scale per 128-K kg block.
__global__ void __launch_bounds__(192) k_group_act8_prep(const ExpDesc* __restrict__ tab, const int* __restrict__ ids,
                                                         const int* __restrict__ order, const __nv_bfloat16* __restrict__ zb,
                                                         int K10, uint8_t* __restrict__ act8, float* __restrict__ act_sc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int p = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = order[p] / K10;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    if (tab[ids[order[p]]].flags & 1) warp_fwht128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const float sc = (am > 0.f) ? (am * (1.0f / 448.0f)) : 0.f;
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    if (lane == 0) act_sc[(size_t)p * 6 + warp] = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) pk |= (uint32_t)f_to_e4m3fn_dev(v[i] * inv) << (8 * i);
    *reinterpret_cast<uint32_t*>(act8 + (size_t)p * 768 + warp * 128 + lane * 4) = pk;
#endif
}

// W2 activation prep -> FP8 E4M3FN + 1 float scale per 128-K kg block.
__global__ void __launch_bounds__(128) k_expert_act8(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                                     const float* __restrict__ h, float clamp_scale,
                                                     uint8_t* __restrict__ a8, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    __shared__ float s[128];
    __shared__ float wr[4];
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
    }
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if ((tid & 31) == 0) wr[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        const float mx = fmaxf(fmaxf(wr[0], wr[1]), fmaxf(wr[2], wr[3]));
        wr[0] = (mx > 0.f) ? (mx * (1.0f / 448.0f)) : 0.f;
        asc[(size_t)p * 32 + blockIdx.x] = wr[0];
    }
    __syncthreads();
    const float sc = wr[0];
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    a8[(size_t)p * 4096 + cb + tid] = f_to_e4m3fn_dev(v * inv);
#endif
}

__global__ void __launch_bounds__(512, 1) k_expert_w1_fp8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const uint8_t* __restrict__ act8, const float* __restrict__ act_sc,
                                                          const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = 6;
    constexpr int XST = 144;
    __shared__ __align__(16) uint8_t xs[2][64][XST];  // 18,432 B (half of fp16!)
    __shared__ float xss[2][64];                       // 512 B
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    // 512 threads x 1 uint4 (16 bytes) = 8192 bytes = 64 rows x 128 bytes
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const uint8_t* ap = act8 + (size_t)(s0 + (valid ? arow : 0)) * COLS + sc16;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Prologue: stage step 0
    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? act_sc[(size_t)(s0 + threadIdx.x) * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? act_sc[(size_t)(s0 + threadIdx.x) * NSTEP + (step + 1)] : 0.f;
        }
        SbRaw rr[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + hh, rr[t]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c1, rr[i], e8p);

        const int pt_end = (cnt + 15) >> 4;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            ncx_fp8_v2i bf;
            float wsc;
            sb_decode8_fp8(d.c1, rr[t], bf, wsc);
            #pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (pt < pt_end) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&xs[cur][pt * 16 + n][16 * t + 8 * hh]);
                    ncx_fp8_v2i af; af[0] = (int32_t)av.x; af[1] = (int32_t)av.y;
                    ncx_f8 z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    z0 = ncx_wmma_fp8(af, bf, z0);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[pt][i] = fmaf(z0[i], wsc * xss[cur][pt * 16 + 8 * hh + i], acc[pt][i]);
                }
            }
        }
        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + 8 * hh + i;
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

__global__ void __launch_bounds__(512, 1) k_expert_w2_fp8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const uint8_t* __restrict__ abuf8, const float* __restrict__ abuf_sc,
                                                          const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = 32;
    constexpr int XST = 144;
    __shared__ __align__(16) uint8_t xs[2][64][XST];  // 18,432 B
    __shared__ float xss[2][64];                       // 512 B
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const int ord = valid ? order[s0 + arow] : 0;
    const uint8_t* ap = abuf8 + (size_t)ord * COLS + sc16;
    const int s_ord = (threadIdx.x < cnt) ? order[s0 + threadIdx.x] : 0;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Prologue: stage step 0
    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
        }
        SbRaw rr[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + hh, rr[t]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c2, rr[i], e8p);

        const int pt_end = (cnt + 15) >> 4;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            ncx_fp8_v2i bf;
            float wsc;
            sb_decode8_fp8(d.c2, rr[t], bf, wsc);
            #pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (pt < pt_end) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&xs[cur][pt * 16 + n][16 * t + 8 * hh]);
                    ncx_fp8_v2i af; af[0] = (int32_t)av.x; af[1] = (int32_t)av.y;
                    ncx_f8 z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    z0 = ncx_wmma_fp8(af, bf, z0);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[pt][i] = fmaf(z0[i], wsc * xss[cur][pt * 16 + 8 * hh + i], acc[pt][i]);
                }
            }
        }
        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + 8 * hh + i;
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

// ---- LOSSLESS INT8 WMMA grouped experts, gfx12 and gfx11 (NCX_GRP_I8=1):
// ALL Compact.strata codecs (DC_MX, DC_E8P, DC_S3) decode LOSSLESSLY to signed int8 via
// existing e2m1x2_4 / neg_bytes / (2q-7) integer helpers (ZERO float dequant, ZERO rounding error!).
// Uses __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 (2x throughput vs f16 WMMA),
// double-buffered xs[2][64][144] int8 (18.4 KiB LDS, 512 threads x 1 uint4 each),
// 1-instruction activation quantization (__float2int_rn), and 32-K int32 accumulation!
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_I8_WMMA 1
#endif
#if defined(NCX_I8_WMMA)
typedef int32_t ncx_gi8_v2i __attribute__((ext_vector_type(2)));
typedef int32_t ncx_gi8_v4i __attribute__((ext_vector_type(4)));
typedef int32_t ncx_gi8_v8i __attribute__((ext_vector_type(8)));

// One tile = 16 tokens (A) x 16 weight rows (B) x 16 k. A lane always decodes 8 of the 16 k of its weight row: chunk 2t + hh.
//   gfx12: a fragment is those 8 bytes; C: token m = 8 * hh + i.
//   gfx11: a fragment is all 16 bytes of row lane % 16 (lanes 16..31 repeat lanes 0..15); C: token m = 2 * i + hh. The half of B a lane lacks comes from lane ^ 16,
//          so the weights are still read and decoded once.
// NCX_I8_G11_EMU (tests only): run the gfx11 layout on a gfx12 card, with the gfx11 instruction rebuilt from the gfx12 one.
#if defined(__GFX11__) || defined(NCX_I8_G11_EMU)
#define NCX_I8_G11 1
typedef ncx_gi8_v4i ncx_i8_frag;
__device__ __forceinline__ uint32_t ncx_x16(uint32_t u) { return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, false, false); }
__device__ __forceinline__ int ncx_i8_tok(int i, int h) { return 2 * i + h; }
__device__ __forceinline__ ncx_i8_frag ncx_i8_b(const ncx_gi8_v2i& b, int hh) {
    const int32_t o0 = (int32_t)ncx_x16((uint32_t)b[0]), o1 = (int32_t)ncx_x16((uint32_t)b[1]);
    ncx_i8_frag f;
    f[0] = hh ? o0 : b[0]; f[1] = hh ? o1 : b[1]; f[2] = hh ? b[0] : o0; f[3] = hh ? b[1] : o1;
    return f;
}
__device__ __forceinline__ ncx_i8_frag ncx_i8_a(const int8_t* k0, int hh) {
    (void)hh;
    const uint4 v = *reinterpret_cast<const uint4*>(k0);
    ncx_i8_frag f; f[0] = (int32_t)v.x; f[1] = (int32_t)v.y; f[2] = (int32_t)v.z; f[3] = (int32_t)v.w;
    return f;
}
#else
typedef ncx_gi8_v2i ncx_i8_frag;
__device__ __forceinline__ int ncx_i8_tok(int i, int h) { return 8 * h + i; }
__device__ __forceinline__ ncx_i8_frag ncx_i8_b(const ncx_gi8_v2i& b, int hh) { (void)hh; return b; }
__device__ __forceinline__ ncx_i8_frag ncx_i8_a(const int8_t* k0, int hh) {
    const uint2 v = *reinterpret_cast<const uint2*>(k0 + 8 * hh);
    ncx_i8_frag f; f[0] = (int32_t)v.x; f[1] = (int32_t)v.y;
    return f;
}
#endif
__device__ __forceinline__ ncx_gi8_v8i ncx_i8_wmma(const ncx_i8_frag& a, const ncx_i8_frag& b, const ncx_gi8_v8i& c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif defined(NCX_I8_G11_EMU)
    const int hh = (threadIdx.x >> 4) & 1;
    ncx_gi8_v2i a2, b2;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {  // like the instruction, only the fragments of lanes 0..15 count
        const uint32_t ao = ncx_x16((uint32_t)a[2 + j]), bo = ncx_x16((uint32_t)b[2 + j]);
        a2[j] = hh ? (int32_t)ao : a[j]; b2[j] = hh ? (int32_t)bo : b[j];
    }
    const ncx_gi8_v8i r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ncx_gi8_v8i{0, 0, 0, 0, 0, 0, 0, 0}, false);
    ncx_gi8_v8i o, d;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = (int32_t)ncx_x16((uint32_t)r[i]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = (2 * i) & 7;  // token 2 i + hh lives in half i >> 2, element (2 i + hh) & 7
        const int32_t e = hh ? r[j + 1] : r[j], x = hh ? o[j + 1] : o[j];
        d[i] = c[i] + (((i >> 2) == hh) ? e : x);
    }
    return d;
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ void sb_decode8_i8(int code, const SbRaw& r, ncx_gi8_v2i& b, float& wsc) {
    if (code == DC_MX) {
        b[0] = (int32_t)e2m1x2_4(r.a & 0xFFFFu);
        b[1] = (int32_t)e2m1x2_4(r.a >> 16);
        wsc = 0.5f * r.eff;
    } else if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        b[0] = (int32_t)neg_bytes(r.b, sign_mask4(sg & 0xFu));
        b[1] = (int32_t)neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
        wsc = r.eff;
    } else {
        // DC_S3: q in 0..7, value = (2q - 7) / 2
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qa = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
            const uint32_t qb = ((r.a >> (2 * (k + 4))) & 3u) | (((r.b >> (k + 4)) & 1u) << 2);
            w0 |= ((uint32_t)((int)(2u * qa) - 7) & 0xFFu) << (8 * k);
            w1 |= ((uint32_t)((int)(2u * qb) - 7) & 0xFFu) << (8 * k);
        }
        b[0] = (int32_t)w0;
        b[1] = (int32_t)w1;
        wsc = 0.5f * r.eff;
    }
}
#endif

#if defined(NCX_I8_WMMA)
__device__ __forceinline__ void sb_load_128k_mx(const uint8_t* __restrict__ base, int rows, int K,
                                                int row, int sbi, int kg, int hh,
                                                uint32_t (&aa)[8], float (&wsc)[4]) {
    const uint8_t* p0 = base + (size_t)row * (K >> 1) + (size_t)sbi * 128 + (size_t)(16 * kg + hh) * 4;
    const uint8_t* sc = base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8 + 4 * kg;
    // Single 4-byte load fetches all 4 ue8m0 scales for the 128-K step (instead of 8 byte loads!)
    uint32_t sc4;
    memcpy(&sc4, sc, 4);
    // Issue all 8 uint32_t weight loads back-to-back (higher MLP, zero redundant address math)
    #pragma unroll
    for (int t = 0; t < 8; ++t) aa[t] = *reinterpret_cast<const uint32_t*>(p0 + t * 8);
    #pragma unroll
    for (int tp = 0; tp < 4; ++tp) wsc[tp] = 0.5f * ue8m0_f((int)((sc4 >> (8 * tp)) & 0xFFu));
}

__device__ __forceinline__ void i8_pair_wmma_f32(const int8_t xs_row[][144],
                                                 const ncx_i8_frag& b0, const ncx_i8_frag& b1, float wsc,
                                                 int tp, int pt, int n, int hh, ncx_f8& facc) {
    const int base_m = pt * 16;
    const ncx_i8_frag a0 = ncx_i8_a(&xs_row[base_m + n][32 * tp], hh), a1 = ncx_i8_a(&xs_row[base_m + n][32 * tp + 16], hh);
    ncx_gi8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
    ia = ncx_i8_wmma(a0, b0, ia);
    ia = ncx_i8_wmma(a1, b1, ia);
    #pragma unroll
    for (int i = 0; i < 8; ++i) facc[i] = fmaf((float)ia[i], wsc, facc[i]);
}

__device__ __forceinline__ void sb_load_128k_i8(int code, const uint8_t* __restrict__ base, int rows, int K,
                                                int row, int sbi, int kg, int hh,
                                                const uint2* __restrict__ s_e8p, SbRaw (&rr)[8]) {
    if (code == DC_MX) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) sb_load1(code, base, rows, K, row, sbi, 16 * kg + 2 * t + hh, rr[t]);
        return;
    }
    const int lane0 = 16 * kg + hh;
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)sb_bytes(code);
    const float eff = ld_half_le(sb) * ((float)sb[2 + (lane0 >> 3)] * (1.0f / 255.0f));
    if (code == DC_E8P) {
        const uint8_t* p16 = sb + 6 + 32 * kg;
        uint32_t aa[8];
        // Issue all 8 global u16 loads back-to-back (higher MLP) before LDS gathers
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            aa[t] = *reinterpret_cast<const uint16_t*>(p16 + (2 * t + hh) * 2);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint2 tv = s_e8p[aa[t] & 255u];
            rr[t].eff = eff;
            rr[t].a = aa[t];
            rr[t].b = tv.x;
            rr[t].c = tv.y;
        }
    } else {
        const uint8_t* p16 = sb + 6 + 32 * kg;
        const uint8_t* p8 = sb + 70 + 16 * kg;
        uint32_t aa[8], bb[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int off = 2 * t + hh;
            aa[t] = *reinterpret_cast<const uint16_t*>(p16 + off * 2);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            bb[t] = (uint32_t)p8[2 * t + hh];
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            rr[t].eff = eff;
            rr[t].a = aa[t];
            rr[t].b = bb[t];
        }
    }
}
#endif

__global__ void __launch_bounds__(192) k_tok_act8_i8_prep(const __nv_bfloat16* __restrict__ zb, int T_tok,
                                                          int8_t* __restrict__ tok8, float* __restrict__ tok_sc) {
#if defined(NCX_I8_WMMA)
    // Rows [0..T-1] = raw, rows [T..2T-1] = fwht128. Quantizes each token ONCE instead of 10x!
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);

    // 1. Raw quant -> row tok
    {
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / 127.0f)) : 0.f;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        if (lane == 0) tok_sc[(size_t)tok * 6 + warp] = sc;
        uint32_t pk = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = __float2int_rn(v[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)q & 0xFFu) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(tok8 + (size_t)tok * 768 + warp * 128 + lane * 4) = pk;
    }

    // 2. FWHT128 quant -> row T_tok + tok
    warp_fwht128(v, lane);
    {
        const size_t row = (size_t)(T_tok + tok);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / 127.0f)) : 0.f;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        if (lane == 0) tok_sc[row * 6 + warp] = sc;
        uint32_t pk = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = __float2int_rn(v[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)q & 0xFFu) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(tok8 + row * 768 + warp * 128 + lane * 4) = pk;
    }
#endif
}

__global__ void __launch_bounds__(192) k_group_act8_i8_prep(const ExpDesc* __restrict__ tab, const int* __restrict__ ids,
                                                            const int* __restrict__ order, const __nv_bfloat16* __restrict__ zb,
                                                            int K10, int8_t* __restrict__ act8, float* __restrict__ act_sc) {
#if defined(NCX_I8_WMMA)
    const int p = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = order[p] / K10;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    if (tab[ids[order[p]]].flags & 1) warp_fwht128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const float sc = (am > 0.f) ? (am * (1.0f / 127.0f)) : 0.f;
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    if (lane == 0) act_sc[(size_t)p * 6 + warp] = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        pk |= ((uint32_t)q & 0xFFu) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(act8 + (size_t)p * 768 + warp * 128 + lane * 4) = pk;
#endif
}

__global__ void __launch_bounds__(128) k_expert_act8_i8(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                                        const float* __restrict__ h, float clamp_scale,
                                                        int8_t* __restrict__ a8, float* __restrict__ asc) {
#if defined(NCX_I8_WMMA)
    __shared__ float s[128];
    __shared__ float wr[4];
    const int ir = blockIdx.y, p = pl[ir];  // pl = the grouped order; h / a8 / asc are indexed by the position in it
    const int tid = threadIdx.x;
    const bool fw = (tab[ids[p]].flags & 2) != 0;
    const int cb = blockIdx.x * 128;
    float v = act_relu2(h[(size_t)ir * 4096 + cb + tid], clamp_scale);
    if (fw) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if ((tid & 31) == 0) wr[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        const float mx = fmaxf(fmaxf(wr[0], wr[1]), fmaxf(wr[2], wr[3]));
        wr[0] = (mx > 0.f) ? (mx * (1.0f / 127.0f)) : 0.f;
        asc[(size_t)ir * 32 + blockIdx.x] = wr[0];
    }
    __syncthreads();
    const float sc = wr[0];
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    a8[(size_t)ir * 4096 + cb + tid] = (int8_t)q;
#endif
}

#if defined(NCX_I8_WMMA)
__device__ __forceinline__ void i8_pair_wmma(const int8_t xs_row[][144], const float xss_row[64],
                                             const ncx_i8_frag& b0, const ncx_i8_frag& b1, float wsc,
                                             int tp, int pt, int n, int hh, ncx_f8& acc) {
    const int base_m = pt * 16;
    const ncx_i8_frag a0 = ncx_i8_a(&xs_row[base_m + n][32 * tp], hh), a1 = ncx_i8_a(&xs_row[base_m + n][32 * tp + 16], hh);
    ncx_gi8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
    ia = ncx_i8_wmma(a0, b0, ia);
    ia = ncx_i8_wmma(a1, b1, ia);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf((float)ia[i], wsc * xss_row[base_m + ncx_i8_tok(i, hh)], acc[i]);
}

__device__ __forceinline__ void i8_pair_wmma_i32(const int8_t xs_row[][144],
                                                 const ncx_i8_frag& b0, const ncx_i8_frag& b1,
                                                 int tp, int pt, int n, int hh, ncx_gi8_v8i& ia) {
    const int base_m = pt * 16;
    const ncx_i8_frag a0 = ncx_i8_a(&xs_row[base_m + n][32 * tp], hh), a1 = ncx_i8_a(&xs_row[base_m + n][32 * tp + 16], hh);
    ia = ncx_i8_wmma(a0, b0, ia);
    ia = ncx_i8_wmma(a1, b1, ia);
}
#endif

__global__ void __launch_bounds__(512, 1) k_expert_w1_i8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const int8_t* __restrict__ act8, const float* __restrict__ act_sc,
                                                         const uint8_t* __restrict__ e8p, int K10, int T_tok, float* __restrict__ h, int skip_mx = 0) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = 6;
    constexpr int XST = 144;
    __shared__ __align__(16) int8_t xs[2][64][XST];
    __shared__ float xss[2][64];
    __shared__ __align__(8) uint2 s_e8p[256];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (skip_mx && d.c1 == DC_MX) return;
    if (d.c1 == DC_E8P && threadIdx.x < 256) {
        s_e8p[threadIdx.x] = reinterpret_cast<const uint2*>(e8p)[threadIdx.x];
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const int ord = valid ? order[s0 + arow] : 0;
    const int tok_off = (d.flags & 1) ? T_tok : 0;
    const int tok_arow = tok_off + ord / K10;
    const int8_t* ap = act8 + (size_t)tok_arow * COLS + sc16;
    const int s_ord = (threadIdx.x < cnt) ? (tok_off + order[s0 + threadIdx.x] / K10) : 0;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
        }
        if (d.c1 != DC_MX) {
            SbRaw rr[8];
            sb_load_128k_i8(d.c1, d.base, ROWS, COLS, row, sbi, kg, hh, s_e8p, rr);
            ncx_gi8_v8i ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia2 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia3 = {0, 0, 0, 0, 0, 0, 0, 0};
            float wsc_step = 0.f;
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i d0, d1;
                float wsc0, wsc1;
                sb_decode8_i8(d.c1, rr[2 * tp], d0, wsc0);
                sb_decode8_i8(d.c1, rr[2 * tp + 1], d1, wsc1);
                if (tp == 0) wsc_step = wsc0;
                const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
                i8_pair_wmma_i32(xs[cur], b0, b1, tp, 0, n, hh, ia0);
                if (cnt > 16) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 1, n, hh, ia1);
                if (cnt > 32) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 2, n, hh, ia2);
                if (cnt > 48) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 3, n, hh, ia3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], wsc_step * xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], wsc_step * xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
            }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], wsc_step * xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
            }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], wsc_step * xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
            }
        } else {
            // Fast DC_MX path: 1x uint32 scale load + 8x back-to-back weight loads + factored xss (4x fewer LDS scale reads!)
            uint32_t mx_aa[8];
            float mx_wsc[4];
            sb_load_128k_mx(d.base, ROWS, COLS, row, sbi, kg, hh, mx_aa, mx_wsc);
            ncx_f8 f0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                const uint32_t a0 = mx_aa[2 * tp];
                const uint32_t a1 = mx_aa[2 * tp + 1];
                ncx_gi8_v2i d0, d1;
                d0[0] = (int32_t)e2m1x2_4(a0 & 0xFFFFu);
                d0[1] = (int32_t)e2m1x2_4(a0 >> 16);
                d1[0] = (int32_t)e2m1x2_4(a1 & 0xFFFFu);
                d1[1] = (int32_t)e2m1x2_4(a1 >> 16);
                const float w = mx_wsc[tp];
                const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
                i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 0, n, hh, f0);
                if (cnt > 16) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 1, n, hh, f1);
                if (cnt > 32) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 2, n, hh, f2);
                if (cnt > 48) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 3, n, hh, f3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf(f0[i], xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf(f1[i], xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
            }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf(f2[i], xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
            }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf(f3[i], xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
            }
        }

        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_i8_tok(i, hh);
            if (m < cnt) h[(size_t)(s0 + m) * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

__global__ void __launch_bounds__(512, 1) k_expert_w2_i8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const int8_t* __restrict__ abuf8, const float* __restrict__ abuf_sc,
                                                         const uint8_t* __restrict__ e8p, float* __restrict__ y, int skip_mx = 0) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = 32;
    constexpr int XST = 144;
    __shared__ __align__(16) int8_t xs[2][64][XST];
    __shared__ float xss[2][64];
    __shared__ __align__(8) uint2 s_e8p[256];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (skip_mx && d.c2 == DC_MX) return;
    if (d.c2 == DC_E8P && threadIdx.x < 256) {
        s_e8p[threadIdx.x] = reinterpret_cast<const uint2*>(e8p)[threadIdx.x];
    }
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const int ord = valid ? (s0 + arow) : 0;  // the activation rows are compact: row i belongs to order[i]
    const int8_t* ap = abuf8 + (size_t)ord * COLS + sc16;
    const int s_ord = (threadIdx.x < cnt) ? (s0 + threadIdx.x) : 0;
    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
        }
        if (d.c2 != DC_MX) {
            SbRaw rr[8];
            sb_load_128k_i8(d.c2, base, ROWS, COLS, row, sbi, kg, hh, s_e8p, rr);
            ncx_gi8_v8i ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia2 = {0, 0, 0, 0, 0, 0, 0, 0};
            ncx_gi8_v8i ia3 = {0, 0, 0, 0, 0, 0, 0, 0};
            float wsc_step = 0.f;
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i d0, d1;
                float wsc0, wsc1;
                sb_decode8_i8(d.c2, rr[2 * tp], d0, wsc0);
                sb_decode8_i8(d.c2, rr[2 * tp + 1], d1, wsc1);
                if (tp == 0) wsc_step = wsc0;
                const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
                i8_pair_wmma_i32(xs[cur], b0, b1, tp, 0, n, hh, ia0);
                if (cnt > 16) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 1, n, hh, ia1);
                if (cnt > 32) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 2, n, hh, ia2);
                if (cnt > 48) i8_pair_wmma_i32(xs[cur], b0, b1, tp, 3, n, hh, ia3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], wsc_step * xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], wsc_step * xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
            }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], wsc_step * xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
            }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], wsc_step * xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
            }
        } else {
            // Fast DC_MX path: 1x uint32 scale load + 8x back-to-back weight loads + factored xss (4x fewer LDS scale reads!)
            uint32_t mx_aa[8];
            float mx_wsc[4];
            sb_load_128k_mx(base, ROWS, COLS, row, sbi, kg, hh, mx_aa, mx_wsc);
            ncx_f8 f0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ncx_f8 f3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                const uint32_t a0 = mx_aa[2 * tp];
                const uint32_t a1 = mx_aa[2 * tp + 1];
                ncx_gi8_v2i d0, d1;
                d0[0] = (int32_t)e2m1x2_4(a0 & 0xFFFFu);
                d0[1] = (int32_t)e2m1x2_4(a0 >> 16);
                d1[0] = (int32_t)e2m1x2_4(a1 & 0xFFFFu);
                d1[1] = (int32_t)e2m1x2_4(a1 >> 16);
                const float w = mx_wsc[tp];
                const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
                i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 0, n, hh, f0);
                if (cnt > 16) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 1, n, hh, f1);
                if (cnt > 32) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 2, n, hh, f2);
                if (cnt > 48) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 3, n, hh, f3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf(f0[i], xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf(f1[i], xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
            }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf(f2[i], xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
            }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf(f3[i], xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
            }
        }

        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_i8_tok(i, hh);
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

// ============================================================================
// GATED EXPERIMENTAL PATH: NCX_EXPERT_IU4=1 (W4A4 v_wmma_i32_16x16x32_iu4)
// Default OFF (0). Uses existing 100% fwht128 Hadamard rotation for activations
// and packs weights losslessly (DC_S3) or via codebook table (DC_E8P) / scaled (DC_MX).
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ uint32_t neg_nibbles8(uint32_t pk, uint32_t sg8) {
    uint32_t out = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int m = (int)((pk >> (4 * k)) & 0xFu);
        if ((sg8 >> k) & 1u) m = -m;
        out |= ((uint32_t)m & 0xFu) << (4 * k);
    }
    return out;
}

__device__ __forceinline__ uint32_t e2m1x2_8_i4(uint32_t packed4bytes) {
    // Map e2m1 (mag in {0,0.5,1,1.5,2,3,4,6}) * (7/6) -> {0,1,1,2,2,4,5,7} in signed int4 [-7, 7]
    constexpr uint32_t lut[8] = {0u, 1u, 1u, 2u, 2u, 4u, 5u, 7u};
    uint32_t out = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t nib = (packed4bytes >> (4 * k)) & 0xFu;
        int v = (int)lut[nib & 7u];
        if (nib & 8u) v = -v;
        out |= ((uint32_t)v & 0xFu) << (4 * k);
    }
    return out;
}

__device__ __forceinline__ uint32_t sb_decode8_i4(int code, const SbRaw& r, float& wsc, float e8p_sc) {
    if (code == DC_S3) {
        // Lossless: (2q - 7) in {-7, -5, -3, -1, 1, 3, 5, 7}
        uint32_t out = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
            out |= ((uint32_t)((int)(2u * q) - 7) & 0xFu) << (4 * k);
        }
        wsc = 0.5f * r.eff;
        return out;
    } else if (code == DC_E8P) {
        // r.b already holds 8 x 4-bit unsigned magnitudes from s_e8p_i4[a & 255]
        wsc = r.eff * e8p_sc;
        return neg_nibbles8(r.b, r.a >> 8);
    } else {
        // DC_MX: e2m1 * (7/6) -> wsc absorbs 6/7
        wsc = r.eff * (6.0f / 7.0f);
        return e2m1x2_8_i4(r.a);
    }
}

__device__ __forceinline__ void i4_pair_wmma_i32(const uint8_t xs_row[][72],
                                                 const ncx_gi8_v2i& b,
                                                 int tp, int pt, int n, int hh, ncx_gi8_v8i& ia) {
    const int base_m = pt * 16;
    // 32 int4 = 16 bytes per tp; hh selects lo/hi 16 int4 = 8 bytes = uint2
    const uint2 av = *reinterpret_cast<const uint2*>(&xs_row[base_m + n][16 * tp + 8 * hh]);
    ncx_gi8_v2i a; a[0] = (int32_t)av.x; a[1] = (int32_t)av.y;
    ia = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, ia, false);
}
#endif

// Build 256-entry packed int4 E8P codebook (1 KiB total) + global scale (max_mag / 7.0f)
__global__ void k_e8p_i4_init(const uint8_t* __restrict__ e8p, uint32_t* __restrict__ tab_i4, float* __restrict__ out_sc) {
    __shared__ uint32_t s_max[256];
    const int tid = threadIdx.x;
    const uint2 tv = reinterpret_cast<const uint2*>(e8p)[tid];
    uint32_t mx = 0u;
    const uint32_t mw[2] = {tv.x, tv.y};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t mag = (mw[k >> 2] >> (8 * (k & 3))) & 0xFFu;
        if (mag > mx) mx = mag;
    }
    s_max[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_max[tid + off] > s_max[tid]) s_max[tid] = s_max[tid + off];
        __syncthreads();
    }
    const float sc = (s_max[0] > 0u) ? ((float)s_max[0] * (1.0f / 7.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if (tid == 0) *out_sc = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t mag = (mw[k >> 2] >> (8 * (k & 3))) & 0xFFu;
        int q = __float2int_rn((float)mag * inv);
        if (q > 7) q = 7;
        pk |= ((uint32_t)q & 0xFu) << (4 * k);
    }
    tab_i4[tid] = pk;
}

// Per-token W1 activation quant + FWHT128 -> packed int4 (768 int4 = 384 B/row)
__global__ void __launch_bounds__(192) k_tok_act4_i4_prep(const __nv_bfloat16* __restrict__ zb, int T_tok,
                                                          uint8_t* __restrict__ tok4, float* __restrict__ tok_sc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);

    // 1. Raw quant -> row tok
    {
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / 7.0f)) : 0.f;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        if (lane == 0) tok_sc[(size_t)tok * 6 + warp] = sc;
        uint16_t pk = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = __float2int_rn(v[i] * inv);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            pk |= (uint16_t)(((uint32_t)q & 0xFu) << (4 * i));
        }
        *reinterpret_cast<uint16_t*>(tok4 + (size_t)tok * 384 + warp * 64 + lane * 2) = pk;
    }

    // 2. FWHT128 quant -> row T_tok + tok
    warp_fwht128(v, lane);
    {
        const size_t row = (size_t)(T_tok + tok);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / 7.0f)) : 0.f;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        if (lane == 0) tok_sc[row * 6 + warp] = sc;
        uint16_t pk = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = __float2int_rn(v[i] * inv);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            pk |= (uint16_t)(((uint32_t)q & 0xFu) << (4 * i));
        }
        *reinterpret_cast<uint16_t*>(tok4 + row * 384 + warp * 64 + lane * 2) = pk;
    }
#endif
}

// W2 activation quant (relu2 + FWHT128) -> packed int4 (4096 int4 = 2048 B/row)
__global__ void __launch_bounds__(128) k_expert_act4_i4(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                                        const float* __restrict__ h, float clamp_scale,
                                                        uint8_t* __restrict__ a4, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    __shared__ float s[128];
    __shared__ float wr[4];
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
    }
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if ((tid & 31) == 0) wr[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        const float mx = fmaxf(fmaxf(wr[0], wr[1]), fmaxf(wr[2], wr[3]));
        wr[0] = (mx > 0.f) ? (mx * (1.0f / 7.0f)) : 0.f;
        asc[(size_t)p * 32 + blockIdx.x] = wr[0];
    }
    __syncthreads();
    const float sc = wr[0];
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    int q = __float2int_rn(v * inv);
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    // Pack pairs of adjacent threads into one byte via shfl_down
    const int q_hi = __shfl_down_sync(0xffffffffu, q, 1);
    if ((tid & 1) == 0) {
        a4[(size_t)p * 2048 + (cb >> 1) + (tid >> 1)] = (uint8_t)(((uint32_t)q & 0xFu) | (((uint32_t)q_hi & 0xFu) << 4));
    }
#endif
}

__global__ void __launch_bounds__(512, 1) k_expert_w1_i4(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const uint8_t* __restrict__ act4, const float* __restrict__ act_sc,
                                                         const uint32_t* __restrict__ e8p_i4, const float* __restrict__ e8p_sc_p,
                                                         int K10, int T_tok, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = 6;
    constexpr int XST = 72;  // 64 bytes/row (128 int4) + 8 pad
    __shared__ __align__(8) uint8_t xs[2][64][XST];  // 9,216 B (HALF of i8!)
    __shared__ float xss[2][64];
    __shared__ uint32_t s_e8p_i4[256];               // 1,024 B (HALF of i8!)
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const float e8p_sc = *e8p_sc_p;
    if (d.c1 == DC_E8P && threadIdx.x < 256) s_e8p_i4[threadIdx.x] = e8p_i4[threadIdx.x];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    // 512 threads load 64 rows x 8 uint2 (64 B/row) = 512 uint2
    const int arow = threadIdx.x >> 3, sc8 = (threadIdx.x & 7) * 8;
    const bool valid = (arow < cnt);
    const int ord = valid ? order[s0 + arow] : 0;
    const int tok_off = (d.flags & 1) ? T_tok : 0;
    const int tok_arow = tok_off + ord / K10;
    const uint8_t* ap = act4 + (size_t)tok_arow * (COLS >> 1) + sc8;
    const int s_ord = (threadIdx.x < cnt) ? (tok_off + order[s0 + threadIdx.x] / K10) : 0;

    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {
        uint2 v = valid ? *reinterpret_cast<const uint2*>(ap) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&xs[0][arow][sc8]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint2 nv = make_uint2(0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint2*>(ap + (step + 1) * 64);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
        }
        SbRaw rr[8];
        if (d.c1 == DC_MX) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + hh, rr[t]);
        } else {
            const int lane0 = 16 * kg + hh;
            const uint8_t* sb = d.base + ((size_t)row * (COLS >> 8) + (size_t)sbi) * (size_t)sb_bytes(d.c1);
            const float eff = ld_half_le(sb) * ((float)sb[2 + (lane0 >> 3)] * (1.0f / 255.0f));
            const uint8_t* p16 = sb + 6 + 32 * kg;
            uint32_t aa[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) aa[t] = *reinterpret_cast<const uint16_t*>(p16 + (2 * t + hh) * 2);
            if (d.c1 == DC_E8P) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) { rr[t].eff = eff; rr[t].a = aa[t]; rr[t].b = s_e8p_i4[aa[t] & 255u]; }
            } else {
                const uint8_t* p8 = sb + 70 + 16 * kg;
                #pragma unroll
                for (int t = 0; t < 8; ++t) { rr[t].eff = eff; rr[t].a = aa[t]; rr[t].b = (uint32_t)p8[2 * t + hh]; }
            }
        }

        if (d.c1 != DC_MX) {
            ncx_gi8_v8i ia0 = {0,0,0,0,0,0,0,0}, ia1 = {0,0,0,0,0,0,0,0};
            ncx_gi8_v8i ia2 = {0,0,0,0,0,0,0,0}, ia3 = {0,0,0,0,0,0,0,0};
            float wsc_step = 0.f;
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i b; float w0, w1;
                b[0] = (int32_t)sb_decode8_i4(d.c1, rr[2 * tp], w0, e8p_sc);
                b[1] = (int32_t)sb_decode8_i4(d.c1, rr[2 * tp + 1], w1, e8p_sc);
                if (tp == 0) wsc_step = w0;
                i4_pair_wmma_i32(xs[cur], b, tp, 0, n, hh, ia0);
                if (cnt > 16) i4_pair_wmma_i32(xs[cur], b, tp, 1, n, hh, ia1);
                if (cnt > 32) i4_pair_wmma_i32(xs[cur], b, tp, 2, n, hh, ia2);
                if (cnt > 48) i4_pair_wmma_i32(xs[cur], b, tp, 3, n, hh, ia3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], wsc_step * xss[cur][8 * hh + i], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], wsc_step * xss[cur][16 + 8 * hh + i], acc[1][i]); }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], wsc_step * xss[cur][32 + 8 * hh + i], acc[2][i]); }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], wsc_step * xss[cur][48 + 8 * hh + i], acc[3][i]); }
        } else {
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i b; float w0, w1;
                b[0] = (int32_t)sb_decode8_i4(d.c1, rr[2 * tp], w0, e8p_sc);
                b[1] = (int32_t)sb_decode8_i4(d.c1, rr[2 * tp + 1], w1, e8p_sc);
                ncx_gi8_v8i ia0 = {0,0,0,0,0,0,0,0};
                i4_pair_wmma_i32(xs[cur], b, tp, 0, n, hh, ia0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], w0 * xss[cur][8 * hh + i], acc[0][i]);
                if (cnt > 16) {
                    ncx_gi8_v8i ia1 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 1, n, hh, ia1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], w0 * xss[cur][16 + 8 * hh + i], acc[1][i]);
                }
                if (cnt > 32) {
                    ncx_gi8_v8i ia2 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 2, n, hh, ia2);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], w0 * xss[cur][32 + 8 * hh + i], acc[2][i]);
                }
                if (cnt > 48) {
                    ncx_gi8_v8i ia3 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 3, n, hh, ia3);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], w0 * xss[cur][48 + 8 * hh + i], acc[3][i]);
                }
            }
        }

        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint2*>(&xs[nxt][arow][sc8]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + 8 * hh + i;
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

__global__ void __launch_bounds__(512, 1) k_expert_w2_i4(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const uint8_t* __restrict__ abuf4, const float* __restrict__ abuf_sc,
                                                         const uint32_t* __restrict__ e8p_i4, const float* __restrict__ e8p_sc_p,
                                                         float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = 32;
    constexpr int XST = 72;
    __shared__ __align__(8) uint8_t xs[2][64][XST];
    __shared__ float xss[2][64];
    __shared__ uint32_t s_e8p_i4[256];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const float e8p_sc = *e8p_sc_p;
    if (d.c2 == DC_E8P && threadIdx.x < 256) s_e8p_i4[threadIdx.x] = e8p_i4[threadIdx.x];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc8 = (threadIdx.x & 7) * 8;
    const bool valid = (arow < cnt);
    const int ord = valid ? order[s0 + arow] : 0;
    const uint8_t* ap = abuf4 + (size_t)ord * (COLS >> 1) + sc8;
    const int s_ord = (threadIdx.x < cnt) ? order[s0 + threadIdx.x] : 0;

    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {
        uint2 v = valid ? *reinterpret_cast<const uint2*>(ap) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&xs[0][arow][sc8]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint2 nv = make_uint2(0u, 0u);
        float nsc = 0.f;
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint2*>(ap + (step + 1) * 64);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
        }
        SbRaw rr[8];
        if (d.c2 == DC_MX) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + hh, rr[t]);
        } else {
            const int lane0 = 16 * kg + hh;
            const uint8_t* sb = base + ((size_t)row * (COLS >> 8) + (size_t)sbi) * (size_t)sb_bytes(d.c2);
            const float eff = ld_half_le(sb) * ((float)sb[2 + (lane0 >> 3)] * (1.0f / 255.0f));
            const uint8_t* p16 = sb + 6 + 32 * kg;
            uint32_t aa[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) aa[t] = *reinterpret_cast<const uint16_t*>(p16 + (2 * t + hh) * 2);
            if (d.c2 == DC_E8P) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) { rr[t].eff = eff; rr[t].a = aa[t]; rr[t].b = s_e8p_i4[aa[t] & 255u]; }
            } else {
                const uint8_t* p8 = sb + 70 + 16 * kg;
                #pragma unroll
                for (int t = 0; t < 8; ++t) { rr[t].eff = eff; rr[t].a = aa[t]; rr[t].b = (uint32_t)p8[2 * t + hh]; }
            }
        }

        if (d.c2 != DC_MX) {
            ncx_gi8_v8i ia0 = {0,0,0,0,0,0,0,0}, ia1 = {0,0,0,0,0,0,0,0};
            ncx_gi8_v8i ia2 = {0,0,0,0,0,0,0,0}, ia3 = {0,0,0,0,0,0,0,0};
            float wsc_step = 0.f;
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i b; float w0, w1;
                b[0] = (int32_t)sb_decode8_i4(d.c2, rr[2 * tp], w0, e8p_sc);
                b[1] = (int32_t)sb_decode8_i4(d.c2, rr[2 * tp + 1], w1, e8p_sc);
                if (tp == 0) wsc_step = w0;
                i4_pair_wmma_i32(xs[cur], b, tp, 0, n, hh, ia0);
                if (cnt > 16) i4_pair_wmma_i32(xs[cur], b, tp, 1, n, hh, ia1);
                if (cnt > 32) i4_pair_wmma_i32(xs[cur], b, tp, 2, n, hh, ia2);
                if (cnt > 48) i4_pair_wmma_i32(xs[cur], b, tp, 3, n, hh, ia3);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], wsc_step * xss[cur][8 * hh + i], acc[0][i]);
            if (cnt > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], wsc_step * xss[cur][16 + 8 * hh + i], acc[1][i]); }
            if (cnt > 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], wsc_step * xss[cur][32 + 8 * hh + i], acc[2][i]); }
            if (cnt > 48) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], wsc_step * xss[cur][48 + 8 * hh + i], acc[3][i]); }
        } else {
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                ncx_gi8_v2i b; float w0, w1;
                b[0] = (int32_t)sb_decode8_i4(d.c2, rr[2 * tp], w0, e8p_sc);
                b[1] = (int32_t)sb_decode8_i4(d.c2, rr[2 * tp + 1], w1, e8p_sc);
                ncx_gi8_v8i ia0 = {0,0,0,0,0,0,0,0};
                i4_pair_wmma_i32(xs[cur], b, tp, 0, n, hh, ia0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][i] = fmaf((float)ia0[i], w0 * xss[cur][8 * hh + i], acc[0][i]);
                if (cnt > 16) {
                    ncx_gi8_v8i ia1 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 1, n, hh, ia1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[1][i] = fmaf((float)ia1[i], w0 * xss[cur][16 + 8 * hh + i], acc[1][i]);
                }
                if (cnt > 32) {
                    ncx_gi8_v8i ia2 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 2, n, hh, ia2);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[2][i] = fmaf((float)ia2[i], w0 * xss[cur][32 + 8 * hh + i], acc[2][i]);
                }
                if (cnt > 48) {
                    ncx_gi8_v8i ia3 = {0,0,0,0,0,0,0,0};
                    i4_pair_wmma_i32(xs[cur], b, tp, 3, n, hh, ia3);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[3][i] = fmaf((float)ia3[i], w0 * xss[cur][48 + 8 * hh + i], acc[3][i]);
                }
            }
        }

        if (step + 1 < NSTEP) {
            *reinterpret_cast<uint2*>(&xs[nxt][arow][sc8]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + 8 * hh + i;
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

// ============================================================================
// Pure DC_MX specialized INT8 WMMA grouped kernels (NCX_MX_SPEC=1|2)
// Removes s_e8p[256] LDS, E8P/S3 branches, and SbRaw rr[8] completely.
// Template PRELOAD: cross-step double-buffered mx_aa[8] + mx_sc4 preload.
// ============================================================================
template <bool PRELOAD>
__global__ void __launch_bounds__(512, 1) k_expert_w1_mx_i8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                            const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                            const int8_t* __restrict__ act8, const float* __restrict__ act_sc,
                                                            int K10, int T_tok, float* __restrict__ h) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = 6;
    constexpr int XST = 144;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.c1 != DC_MX) return;

    __shared__ __align__(16) int8_t xs[2][64][XST];
    __shared__ float xss[2][64];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const int ord = valid ? order[s0 + arow] : 0;
    const int tok_off = (d.flags & 1) ? T_tok : 0;
    const int8_t* ap = act8 + (size_t)(tok_off + ord / K10) * COLS + sc16;
    const int s_ord = (threadIdx.x < cnt) ? (tok_off + order[s0 + threadIdx.x] / K10) : 0;

    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u,0u,0u,0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    uint32_t cur_aa[8]; float cur_wsc[4];
    if constexpr (PRELOAD) sb_load_128k_mx(d.base, ROWS, COLS, row, 0, 0, hh, cur_aa, cur_wsc);

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u,0u,0u,0u);
        float nsc = 0.f;
        uint32_t nxt_aa[8]; float nxt_wsc[4];
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? act_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
            if constexpr (PRELOAD) sb_load_128k_mx(d.base, ROWS, COLS, row, (step + 1) >> 1, (step + 1) & 1, hh, nxt_aa, nxt_wsc);
        }
        uint32_t mx_aa[8]; float mx_wsc[4];
        if constexpr (PRELOAD) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) mx_aa[t] = cur_aa[t];
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) mx_wsc[tp] = cur_wsc[tp];
        } else {
            sb_load_128k_mx(d.base, ROWS, COLS, row, sbi, kg, hh, mx_aa, mx_wsc);
        }

        ncx_f8 f0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            const uint32_t a0 = mx_aa[2 * tp], a1 = mx_aa[2 * tp + 1];
            ncx_gi8_v2i d0, d1;
            d0[0] = (int32_t)e2m1x2_4(a0 & 0xFFFFu);
            d0[1] = (int32_t)e2m1x2_4(a0 >> 16);
            d1[0] = (int32_t)e2m1x2_4(a1 & 0xFFFFu);
            d1[1] = (int32_t)e2m1x2_4(a1 >> 16);
            const float w = mx_wsc[tp];
            const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
            i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 0, n, hh, f0);
            if (cnt > 16) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 1, n, hh, f1);
            if (cnt > 32) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 2, n, hh, f2);
            if (cnt > 48) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 3, n, hh, f3);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[0][i] = fmaf(f0[i], xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
        if (cnt > 16) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][i] = fmaf(f1[i], xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
        }
        if (cnt > 32) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[2][i] = fmaf(f2[i], xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
        }
        if (cnt > 48) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[3][i] = fmaf(f3[i], xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
        }

        if (step + 1 < NSTEP) {
            if constexpr (PRELOAD) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) cur_aa[t] = nxt_aa[t];
                #pragma unroll
                for (int tp = 0; tp < 4; ++tp) cur_wsc[tp] = nxt_wsc[tp];
            }
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_i8_tok(i, hh);
            if (m < cnt) h[(size_t)(s0 + m) * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}

template <bool PRELOAD>
__global__ void __launch_bounds__(512, 1) k_expert_w2_mx_i8(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                            const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                            const int8_t* __restrict__ abuf8, const float* __restrict__ abuf_sc,
                                                            float* __restrict__ y) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = 32;
    constexpr int XST = 144;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.c2 != DC_MX) return;

    __shared__ __align__(16) int8_t xs[2][64][XST];
    __shared__ float xss[2][64];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256 + warp * 16;
    const int row = r0 + n;
    const int arow = threadIdx.x >> 3, sc16 = (threadIdx.x & 7) * 16;
    const bool valid = (arow < cnt);
    const int ord = valid ? (s0 + arow) : 0;  // the activation rows are compact: row i belongs to order[i]
    const int8_t* ap = abuf8 + (size_t)ord * COLS + sc16;
    const int s_ord = (threadIdx.x < cnt) ? (s0 + threadIdx.x) : 0;

    ncx_f8 acc[4];
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) acc[pt] = ncx_f8{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        uint4 v = valid ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u,0u,0u,0u);
        *reinterpret_cast<uint4*>(&xs[0][arow][sc16]) = v;
        if (threadIdx.x < 64) xss[0][threadIdx.x] = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP] : 0.f;
        __syncthreads();
    }

    uint32_t cur_aa[8]; float cur_wsc[4];
    if constexpr (PRELOAD) sb_load_128k_mx(base, ROWS, COLS, row, 0, 0, hh, cur_aa, cur_wsc);

    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sbi = step >> 1, kg = step & 1;
        uint4 nv = make_uint4(0u,0u,0u,0u);
        float nsc = 0.f;
        uint32_t nxt_aa[8]; float nxt_wsc[4];
        if (step + 1 < NSTEP) {
            if (valid) nv = *reinterpret_cast<const uint4*>(ap + (step + 1) * 128);
            if (threadIdx.x < 64) nsc = (threadIdx.x < cnt) ? abuf_sc[(size_t)s_ord * NSTEP + (step + 1)] : 0.f;
            if constexpr (PRELOAD) sb_load_128k_mx(base, ROWS, COLS, row, (step + 1) >> 1, (step + 1) & 1, hh, nxt_aa, nxt_wsc);
        }
        uint32_t mx_aa[8]; float mx_wsc[4];
        if constexpr (PRELOAD) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) mx_aa[t] = cur_aa[t];
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) mx_wsc[tp] = cur_wsc[tp];
        } else {
            sb_load_128k_mx(base, ROWS, COLS, row, sbi, kg, hh, mx_aa, mx_wsc);
        }

        ncx_f8 f0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ncx_f8 f3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            const uint32_t a0 = mx_aa[2 * tp], a1 = mx_aa[2 * tp + 1];
            ncx_gi8_v2i d0, d1;
            d0[0] = (int32_t)e2m1x2_4(a0 & 0xFFFFu);
            d0[1] = (int32_t)e2m1x2_4(a0 >> 16);
            d1[0] = (int32_t)e2m1x2_4(a1 & 0xFFFFu);
            d1[1] = (int32_t)e2m1x2_4(a1 >> 16);
            const float w = mx_wsc[tp];
            const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh);
            i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 0, n, hh, f0);
            if (cnt > 16) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 1, n, hh, f1);
            if (cnt > 32) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 2, n, hh, f2);
            if (cnt > 48) i8_pair_wmma_f32(xs[cur], b0, b1, w, tp, 3, n, hh, f3);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[0][i] = fmaf(f0[i], xss[cur][ncx_i8_tok(i, hh)], acc[0][i]);
        if (cnt > 16) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][i] = fmaf(f1[i], xss[cur][16 + ncx_i8_tok(i, hh)], acc[1][i]);
        }
        if (cnt > 32) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[2][i] = fmaf(f2[i], xss[cur][32 + ncx_i8_tok(i, hh)], acc[2][i]);
        }
        if (cnt > 48) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[3][i] = fmaf(f3[i], xss[cur][48 + ncx_i8_tok(i, hh)], acc[3][i]);
        }

        if (step + 1 < NSTEP) {
            if constexpr (PRELOAD) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) cur_aa[t] = nxt_aa[t];
                #pragma unroll
                for (int tp = 0; tp < 4; ++tp) cur_wsc[tp] = nxt_wsc[tp];
            }
            *reinterpret_cast<uint4*>(&xs[nxt][arow][sc16]) = nv;
            if (threadIdx.x < 64) xss[nxt][threadIdx.x] = nsc;
            __syncthreads();
        }
    }
    #pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_i8_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = acc[pt][i];
        }
    }
#endif
}
