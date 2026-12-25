// ncx_hip_gemm.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) prefill GEMM of the S8_K trunk on f16 WMMA (sp-hip lane). Included by ncx_kernels.cu after ncx_expert_grouped.inc
// (it uses that file's WMMA helpers).
//
// y[M, N] = W x[M, K] with W = int8 q[N][K] and one float scale per 64 weights (stored FWHT-rotated, so x gets the 128-block Walsh-Hadamard transform first).
// The old path dequantised the whole matrix to bf16 for every chunk (N*K*2 bytes written + read) and ran a hipBLAS bf16 GEMM. Here the int8 weights are read once per
// 64-token block, converted to f16 (q * scale) in registers and fed to v_wmma_f32_16x16x16_f16; the activations are prepared once per call as f16 (k_xprep_h).
//   block = 8 warps; a warp owns 16 weight rows, the block 128 rows x 64 tokens (4 token tiles, 4 accumulators per lane); K goes through shared memory in tiles of 256.
//   gfx12: a lane reads 16 consecutive weights (k0 + 16h .. +15 of a 32-wide super-tile) and uses them for two tiles; the A fragments use the same k permutation.
//   gfx11: a lane reads the 16 weights of a tile (lanes 16..31 repeat lanes 0..15) with natural k order.
#pragma once

#define NCX_GEMM_MT 128   // tokens per block (was 64; staged in 64-token halves through static smem; 256 measured worse)
#define NCX_GEMM_KT 256  // K per shared-memory tile
#define NCX_GEMM_XST (NCX_GEMM_KT + 8)

__global__ void k_xprep_h(const __nv_bfloat16* __restrict__ x, int K, int fwht, _Float16* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = (_Float16)v;
}

template <typename OutT>
__global__ void __launch_bounds__(256) k_gemm_q8_w(const int8_t* __restrict__ q, const float* __restrict__ sc, const _Float16* __restrict__ xh, int M, int N, int K,
                                                    OutT* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    __shared__ __align__(16) _Float16 xs_gemm[64 * NCX_GEMM_XST];  // static: the block covers MT tokens in 64-token halves
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * NCX_GEMM_MT;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    ncx_f8 acc[NCX_GEMM_MT / 16];
    #pragma unroll
    for (int j = 0; j < NCX_GEMM_MT / 16; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int half = 0; half < NCX_GEMM_MT / 64; ++half) {
    const int m0h = m0 + half * 64;
    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < 64 * (NCX_GEMM_KT / 8); i += 256) {  // 64 rows x 32 uint4
            const int mm = i >> 5, c8 = i & 31;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0h + mm < M) v = *reinterpret_cast<const uint4*>(xh + (size_t)(m0h + mm) * K + kt + c8 * 8);
            *reinterpret_cast<uint4*>(&xs_gemm[mm * NCX_GEMM_XST + c8 * 8]) = v;
        }
        __syncthreads();
        if (!live) continue;
        #pragma unroll 2
        for (int st = 0; st < NCX_GEMM_KT / 32; ++st) {  // super-tile of 32 k = two 16 x 16 tiles
            const int k0 = kt + st * 32;
            const float e = sr[k0 >> 6];
#if defined(__GFX12__)
            const uint4 qq = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);  // this lane's 16 weights
            const int8_t* qb = reinterpret_cast<const int8_t*>(&qq);
            ncx_frag b0, b1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { b0[j] = (_Float16)((float)qb[j] * e); b1[j] = (_Float16)((float)qb[8 + j] * e); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const _Float16* xp = &xs_gemm[(16 * j + n) * NCX_GEMM_XST + st * 32 + 16 * hh];
                const ncx_frag a0 = *reinterpret_cast<const ncx_h8*>(xp), a1 = *reinterpret_cast<const ncx_h8*>(xp + 8);
                acc[half * 4 + j] = ncx_wmma(a0, b0, acc[half * 4 + j]);
                acc[half * 4 + j] = ncx_wmma(a1, b1, acc[half * 4 + j]);
            }
#else
            const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0), q1 = *reinterpret_cast<const uint4*>(qr + k0 + 16);
            const int8_t* p0 = reinterpret_cast<const int8_t*>(&q0);
            const int8_t* p1 = reinterpret_cast<const int8_t*>(&q1);
            ncx_frag b0, b1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) { b0[j] = (_Float16)((float)p0[j] * e); b1[j] = (_Float16)((float)p1[j] * e); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[half * 4 + j] = ncx_wmma(ncx_load_a(xs_gemm, NCX_GEMM_XST, 16 * j + n, st * 32, hh), b0, acc[half * 4 + j]);
                acc[half * 4 + j] = ncx_wmma(ncx_load_a(xs_gemm, NCX_GEMM_XST, 16 * j + n, st * 32 + 16, hh), b1, acc[half * 4 + j]);
            }
#endif
        }
    }
    }  // half
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < NCX_GEMM_MT / 16; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + 16 * j + ncx_tok(i, hh);
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

// ---- INT8 WMMA trunk GEMM (NCX_TRUNK_I8=1); gfx11 has NCX_GEMM_V=6 and 7 only ----
// Uses native __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 (2x throughput vs f16 WMMA),
// single-buffered 128-token tile (each weight read ONCE and reused across all 8 token tiles!).
#if defined(NCX_I8_WMMA)
typedef int32_t ncx_i8_v2i __attribute__((ext_vector_type(2)));
typedef int32_t ncx_i8_v8i __attribute__((ext_vector_type(8)));
#endif

// One wave owns one 128-block (lane l: elements 4l .. 4l+3): the transform runs in registers, no LDS and no barriers. Same butterfly order as fwht128_smem, so the same bits.
__global__ void __launch_bounds__(256) k_xprep_i8(const __nv_bfloat16* __restrict__ x, int K, int fwht,
                                                    int8_t* __restrict__ xq, float* __restrict__ xsc) {
#if defined(NCX_I8_WMMA)
    const int lane = threadIdx.x & 31, m = blockIdx.y, cb = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (cb * 128 >= K) return;
    const size_t at = (size_t)m * K + cb * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(x + at);
    float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xFFFF0000u), __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xFFFF0000u)};
    auto x16 = [](float f) { const uint32_t u = __float_as_uint(f); return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, false, false)); };
    if (fwht) {
        const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float t = v[i];
            t = xb_bfly<1>(t, lane); t = xb_bfly<2>(t, lane); t = xb_bfly<4>(t, lane); t = xb_bfly<8>(t, lane);
            const float o = x16(t);
            v[i] = ((lane & 16) ? (o - t) : (t + o)) * 0.08838834764831845f;  // 1/sqrt(128)
        }
    }
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx = fmaxf(mx, x16(mx)); mx = fmaxf(mx, xb_xor16<8>(mx)); mx = fmaxf(mx, xb_xor16<4>(mx)); mx = fmaxf(mx, xb_xor16<2>(mx)); mx = fmaxf(mx, xb_xor16<1>(mx));
    const float sc = (mx > 0.f) ? (mx * (1.0f / 127.0f)) : 0.f;
    if (lane == 0) xsc[(size_t)m * (K >> 7) + cb] = sc;
    const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    uint32_t u = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qv = __float2int_rn(v[i] * inv);
        qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        u |= ((uint32_t)qv & 0xFFu) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(xq + at) = u;
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(256) k_gemm_q8_i8(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                     const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                     int M, int N, int K, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int XST8 = NCX_GEMM_KT + 16;  // 272 bytes, 16-byte aligned
    __shared__ __align__(16) int8_t xs_i8[128 * XST8];   // 34,816 B
    __shared__ float xs_sc[2][128];                       // 1,024 B (2 x 128-K blocks per kt=256)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * 128;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    const int nkb = K >> 7;
    ncx_f8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        const int kb0 = kt >> 7;
        #pragma unroll
        for (int i = threadIdx.x; i < 128 * (NCX_GEMM_KT / 16); i += 256) {
            const int mm = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)(m0 + mm) * K + kt + c16 * 16);
            *reinterpret_cast<uint4*>(&xs_i8[mm * XST8 + c16 * 16]) = v;
        }
        if (threadIdx.x < 128) {
            const int mm = threadIdx.x;
            const bool vm = (m0 + mm < M);
            xs_sc[0][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0] : 0.f;
            xs_sc[1][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0 + 1] : 0.f;
        }
        __syncthreads();
        if (live) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int k0 = kt + g * 64;
                const float ws = sr[k0 >> 6];
                const int sh = g >> 1;
                const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);
                const uint4 q1 = *reinterpret_cast<const uint4*>(qr + k0 + 32 + 16 * hh);
                ncx_i8_v2i b0, b1, b2, b3;
                b0[0] = (int32_t)q0.x; b0[1] = (int32_t)q0.y;
                b1[0] = (int32_t)q0.z; b1[1] = (int32_t)q0.w;
                b2[0] = (int32_t)q1.x; b2[1] = (int32_t)q1.y;
                b3[0] = (int32_t)q1.z; b3[1] = (int32_t)q1.w;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int8_t* xp0 = &xs_i8[(16 * j + n) * XST8 + g * 64 + 16 * hh];
                    const int8_t* xp1 = xp0 + 32;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp1);
                    ncx_i8_v2i a0, a1, a2, a3;
                    a0[0] = (int32_t)x0.x; a0[1] = (int32_t)x0.y;
                    a1[0] = (int32_t)x0.z; a1[1] = (int32_t)x0.w;
                    a2[0] = (int32_t)x1.x; a2[1] = (int32_t)x1.y;
                    a3[0] = (int32_t)x1.z; a3[1] = (int32_t)x1.w;
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, ia, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s_tot = ws * xs_sc[sh][16 * j + 8 * hh + i];
                        acc[j][i] = fmaf((float)ia[i], s_tot, acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + 16 * j + 8 * hh + i;
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}


// ============================================================================
// Spill-free k_gemm_q8_i8 variants (NCX_GEMM_V=1|4|5)
// V=1: 128x128, 256t, unroll 1 on g (237 VGPR, 0 spill -> 3178.6 tok/s NOCOPY!)
// V=4: 128x128, 512t (8x2 warps), acc[4], unroll 1 on g
// V=5: 128x64,  256t, acc[4], 17.4 KiB LDS, unroll 1 on g
// ============================================================================
template <typename OutT>
__global__ void __launch_bounds__(256) k_gemm_q8_i8_v1(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                        int M, int N, int K, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int XST8 = NCX_GEMM_KT + 16;
    __shared__ __align__(16) int8_t xs_i8[128 * XST8];
    __shared__ float xs_sc[2][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * 128;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    const int nkb = K >> 7;
    ncx_f8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        const int kb0 = kt >> 7;
        #pragma unroll
        for (int i = threadIdx.x; i < 128 * (NCX_GEMM_KT / 16); i += 256) {
            const int mm = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)(m0 + mm) * K + kt + c16 * 16);
            *reinterpret_cast<uint4*>(&xs_i8[mm * XST8 + c16 * 16]) = v;
        }
        if (threadIdx.x < 128) {
            const int mm = threadIdx.x;
            const bool vm = (m0 + mm < M);
            xs_sc[0][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0] : 0.f;
            xs_sc[1][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0 + 1] : 0.f;
        }
        __syncthreads();
        if (live) {
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const int k0 = kt + g * 64;
                const float ws = sr[k0 >> 6];
                const int sh = g >> 1;
                const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);
                const uint4 q1 = *reinterpret_cast<const uint4*>(qr + k0 + 32 + 16 * hh);
                ncx_i8_v2i b0 = {(int32_t)q0.x, (int32_t)q0.y};
                ncx_i8_v2i b1 = {(int32_t)q0.z, (int32_t)q0.w};
                ncx_i8_v2i b2 = {(int32_t)q1.x, (int32_t)q1.y};
                ncx_i8_v2i b3 = {(int32_t)q1.z, (int32_t)q1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int8_t* xp0 = &xs_i8[(16 * j + n) * XST8 + g * 64 + 16 * hh];
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp0 + 32);
                    ncx_i8_v2i a0 = {(int32_t)x0.x, (int32_t)x0.y};
                    ncx_i8_v2i a1 = {(int32_t)x0.z, (int32_t)x0.w};
                    ncx_i8_v2i a2 = {(int32_t)x1.x, (int32_t)x1.y};
                    ncx_i8_v2i a3 = {(int32_t)x1.z, (int32_t)x1.w};
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, ia, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[j][i] = fmaf((float)ia[i], ws * xs_sc[sh][16 * j + 8 * hh + i], acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + 16 * j + 8 * hh + i;
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(512) k_gemm_q8_i8_v4(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                        int M, int N, int K, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int XST8 = NCX_GEMM_KT + 16;
    __shared__ __align__(16) int8_t xs_i8[128 * XST8];
    __shared__ float xs_sc[2][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int nw = warp & 7, mw = warp >> 3;
    const int m0 = blockIdx.y * 128;
    const int m_off = mw * 64;
    const int r0 = blockIdx.x * 128 + nw * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    const int nkb = K >> 7;
    ncx_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        const int kb0 = kt >> 7;
        #pragma unroll
        for (int i = threadIdx.x; i < 128 * (NCX_GEMM_KT / 16); i += 512) {
            const int mm = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)(m0 + mm) * K + kt + c16 * 16);
            *reinterpret_cast<uint4*>(&xs_i8[mm * XST8 + c16 * 16]) = v;
        }
        if (threadIdx.x < 128) {
            const int mm = threadIdx.x;
            const bool vm = (m0 + mm < M);
            xs_sc[0][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0] : 0.f;
            xs_sc[1][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0 + 1] : 0.f;
        }
        __syncthreads();
        if (live) {
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const int k0 = kt + g * 64;
                const float ws = sr[k0 >> 6];
                const int sh = g >> 1;
                const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);
                const uint4 q1 = *reinterpret_cast<const uint4*>(qr + k0 + 32 + 16 * hh);
                ncx_i8_v2i b0 = {(int32_t)q0.x, (int32_t)q0.y};
                ncx_i8_v2i b1 = {(int32_t)q0.z, (int32_t)q0.w};
                ncx_i8_v2i b2 = {(int32_t)q1.x, (int32_t)q1.y};
                ncx_i8_v2i b3 = {(int32_t)q1.z, (int32_t)q1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t* xp0 = &xs_i8[(m_off + 16 * j + n) * XST8 + g * 64 + 16 * hh];
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp0 + 32);
                    ncx_i8_v2i a0 = {(int32_t)x0.x, (int32_t)x0.y};
                    ncx_i8_v2i a1 = {(int32_t)x0.z, (int32_t)x0.w};
                    ncx_i8_v2i a2 = {(int32_t)x1.x, (int32_t)x1.y};
                    ncx_i8_v2i a3 = {(int32_t)x1.z, (int32_t)x1.w};
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, ia, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[j][i] = fmaf((float)ia[i], ws * xs_sc[sh][m_off + 16 * j + 8 * hh + i], acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + m_off + 16 * j + 8 * hh + i;
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(512) k_gemm_q8_i8_v4s(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                        int M, int N, int K, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int XST8 = NCX_GEMM_KT + 16;
    __shared__ __align__(16) int8_t xs_i8[128 * XST8];
    __shared__ float xs_sc[2][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int nw = warp & 7, mw = warp >> 3;
    const int m0 = blockIdx.x * 128;
    const int m_off = mw * 64;
    const int r0 = blockIdx.y * 128 + nw * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    const int nkb = K >> 7;
    ncx_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        const int kb0 = kt >> 7;
        #pragma unroll
        for (int i = threadIdx.x; i < 128 * (NCX_GEMM_KT / 16); i += 512) {
            const int mm = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)(m0 + mm) * K + kt + c16 * 16);
            *reinterpret_cast<uint4*>(&xs_i8[mm * XST8 + c16 * 16]) = v;
        }
        if (threadIdx.x < 128) {
            const int mm = threadIdx.x;
            const bool vm = (m0 + mm < M);
            xs_sc[0][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0] : 0.f;
            xs_sc[1][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0 + 1] : 0.f;
        }
        __syncthreads();
        if (live) {
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const int k0 = kt + g * 64;
                const float ws = sr[k0 >> 6];
                const int sh = g >> 1;
                const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);
                const uint4 q1 = *reinterpret_cast<const uint4*>(qr + k0 + 32 + 16 * hh);
                ncx_i8_v2i b0 = {(int32_t)q0.x, (int32_t)q0.y};
                ncx_i8_v2i b1 = {(int32_t)q0.z, (int32_t)q0.w};
                ncx_i8_v2i b2 = {(int32_t)q1.x, (int32_t)q1.y};
                ncx_i8_v2i b3 = {(int32_t)q1.z, (int32_t)q1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t* xp0 = &xs_i8[(m_off + 16 * j + n) * XST8 + g * 64 + 16 * hh];
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp0 + 32);
                    ncx_i8_v2i a0 = {(int32_t)x0.x, (int32_t)x0.y};
                    ncx_i8_v2i a1 = {(int32_t)x0.z, (int32_t)x0.w};
                    ncx_i8_v2i a2 = {(int32_t)x1.x, (int32_t)x1.y};
                    ncx_i8_v2i a3 = {(int32_t)x1.z, (int32_t)x1.w};
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, ia, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[j][i] = fmaf((float)ia[i], ws * xs_sc[sh][m_off + 16 * j + 8 * hh + i], acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + m_off + 16 * j + 8 * hh + i;
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

// v6: v4's arithmetic (same operation order, bit-identical), but the block walks the TOKENS first (blockIdx.x = token block): neighbouring work groups read the same weight rows, which then
// come out of L2, and the much smaller activation matrix is what gets re-read. The activations are double-buffered in steps of 128 columns, so the loads of the next step run under the maths of this one.
//   MT tokens x (8192 / MT) weight rows per block of 512 threads
template <typename OutT, int MT>
__global__ void __launch_bounds__(512) k_gemm_q8_i8_v6(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                        int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_I8_WMMA)
    constexpr int NW = 16 * 64 / MT, NR = 16 * NW, NL = MT / 64;  // warps over the weight rows, rows per block, activation rows staged per thread
    __shared__ __align__(16) int8_t xs[2][MT][144];
    __shared__ float xss[2][MT];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int nw = warp % NW, mw = warp / NW;
    const int m0 = blockIdx.x * MT, m_off = mw * 64;
    const int r0 = blockIdx.y * NR + nw * 16;
    const bool live = r0 < N;
    const int row = live ? r0 + n : 0;
    const int8_t* qr = q + (size_t)row * K + 16 * hh;
    const float* sr = sc + (size_t)row * (K >> 6);
    const int nkb = K >> 7, NSTEP = nkb;
    auto fetch = [&](int step, uint4 (&v)[NL], float& s) {
        #pragma unroll
        for (int l = 0; l < NL; ++l) {
            const int mm = m0 + l * 64 + (tid >> 3);
            v[l] = mm < M ? *reinterpret_cast<const uint4*>(xq + (size_t)mm * K + step * 128 + (tid & 7) * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
        s = (tid < MT && m0 + tid < M) ? xsc[(size_t)(m0 + tid) * nkb + step] : 0.f;
    };
    auto stage = [&](int b, const uint4 (&v)[NL], float s) {
        #pragma unroll
        for (int l = 0; l < NL; ++l) *reinterpret_cast<uint4*>(&xs[b][l * 64 + (tid >> 3)][(tid & 7) * 16]) = v[l];
        if (tid < MT) xss[b][tid] = s;
        __syncthreads();
    };
    ncx_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 w[4];
    float2 ws;
    auto load_w = [&](int step, uint4 (&d)[4], float2& f) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) d[g] = *reinterpret_cast<const uint4*>(qr + step * 128 + g * 32);
        f = make_float2(sr[2 * step], sr[2 * step + 1]);
    };
    {
        uint4 v[NL];
        float s;
        fetch(0, v, s);
        load_w(0, w, ws);
        stage(0, v, s);
    }
    #pragma unroll 1
    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1;
        const bool more = step + 1 < NSTEP;
        uint4 nv[NL], nwt[4];
        float ns = 0.f;
        float2 nws = make_float2(0.f, 0.f);
        if (more) { fetch(step + 1, nv, ns); load_w(step + 1, nwt, nws); }
        if (live) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float wsg = g ? ws.y : ws.x;
                const ncx_i8_v2i d0 = {(int32_t)w[2 * g].x, (int32_t)w[2 * g].y}, d1 = {(int32_t)w[2 * g].z, (int32_t)w[2 * g].w};
                const ncx_i8_v2i d2 = {(int32_t)w[2 * g + 1].x, (int32_t)w[2 * g + 1].y}, d3 = {(int32_t)w[2 * g + 1].z, (int32_t)w[2 * g + 1].w};
                const ncx_i8_frag b0 = ncx_i8_b(d0, hh), b1 = ncx_i8_b(d1, hh), b2 = ncx_i8_b(d2, hh), b3 = ncx_i8_b(d3, hh);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    XB_FENCE();
#if defined(NCX_I8_G11)
                    // the k order of ncx_i8_b: the 8 columns of half 0, then those of half 1 (16 further on)
                    const uint4* xp = reinterpret_cast<const uint4*>(&xs[cur][m_off + 16 * j + n][g * 64]);
                    const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    const ncx_i8_frag a0 = {(int32_t)x0.x, (int32_t)x0.y, (int32_t)x1.x, (int32_t)x1.y}, a1 = {(int32_t)x0.z, (int32_t)x0.w, (int32_t)x1.z, (int32_t)x1.w};
                    const ncx_i8_frag a2 = {(int32_t)x2.x, (int32_t)x2.y, (int32_t)x3.x, (int32_t)x3.y}, a3 = {(int32_t)x2.z, (int32_t)x2.w, (int32_t)x3.z, (int32_t)x3.w};
#else
                    const int8_t* xp0 = &xs[cur][m_off + 16 * j + n][g * 64 + 16 * hh];
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp0 + 32);
                    ncx_i8_v2i a0 = {(int32_t)x0.x, (int32_t)x0.y}, a1 = {(int32_t)x0.z, (int32_t)x0.w};
                    ncx_i8_v2i a2 = {(int32_t)x1.x, (int32_t)x1.y}, a3 = {(int32_t)x1.z, (int32_t)x1.w};
#endif
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = ncx_i8_wmma(a0, b0, ia);
                    ia = ncx_i8_wmma(a1, b1, ia);
                    ia = ncx_i8_wmma(a2, b2, ia);
                    ia = ncx_i8_wmma(a3, b3, ia);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf((float)ia[i], wsg * xss[cur][m_off + 16 * j + ncx_i8_tok(i, hh)], acc[j][i]);
                }
            }
        }
        if (more) {
            stage(cur ^ 1, nv, ns);
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[g] = nwt[g];
            ws = nws;
        }
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + m_off + 16 * j + ncx_i8_tok(i, hh);
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(256) k_gemm_q8_i8_v5(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                        int M, int N, int K, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int MT = 64;
    constexpr int XST8 = NCX_GEMM_KT + 16;
    __shared__ __align__(16) int8_t xs_i8[MT * XST8];
    __shared__ float xs_sc[2][MT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * MT;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    const int nkb = K >> 7;
    ncx_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        const int kb0 = kt >> 7;
        #pragma unroll
        for (int i = threadIdx.x; i < MT * (NCX_GEMM_KT / 16); i += 256) {
            const int mm = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xq + (size_t)(m0 + mm) * K + kt + c16 * 16);
            *reinterpret_cast<uint4*>(&xs_i8[mm * XST8 + c16 * 16]) = v;
        }
        if (threadIdx.x < MT) {
            const int mm = threadIdx.x;
            const bool vm = (m0 + mm < M);
            xs_sc[0][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0] : 0.f;
            xs_sc[1][mm] = vm ? xsc[(size_t)(m0 + mm) * nkb + kb0 + 1] : 0.f;
        }
        __syncthreads();
        if (live) {
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const int k0 = kt + g * 64;
                const float ws = sr[k0 >> 6];
                const int sh = g >> 1;
                const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);
                const uint4 q1 = *reinterpret_cast<const uint4*>(qr + k0 + 32 + 16 * hh);
                ncx_i8_v2i b0 = {(int32_t)q0.x, (int32_t)q0.y};
                ncx_i8_v2i b1 = {(int32_t)q0.z, (int32_t)q0.w};
                ncx_i8_v2i b2 = {(int32_t)q1.x, (int32_t)q1.y};
                ncx_i8_v2i b3 = {(int32_t)q1.z, (int32_t)q1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t* xp0 = &xs_i8[(16 * j + n) * XST8 + g * 64 + 16 * hh];
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp0);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp0 + 32);
                    ncx_i8_v2i a0 = {(int32_t)x0.x, (int32_t)x0.y};
                    ncx_i8_v2i a1 = {(int32_t)x0.z, (int32_t)x0.w};
                    ncx_i8_v2i a2 = {(int32_t)x1.x, (int32_t)x1.y};
                    ncx_i8_v2i a3 = {(int32_t)x1.z, (int32_t)x1.w};
                    ncx_i8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, ia, false);
                    ia = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, ia, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[j][i] = fmaf((float)ia[i], ws * xs_sc[sh][16 * j + 8 * hh + i], acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + 16 * j + 8 * hh + i;
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

static int8_t* g_xq_i8 = nullptr;
static size_t g_xq_i8_cap = 0;
static float* g_xsc_i8 = nullptr;
static size_t g_xsc_i8_cap = 0;

static _Float16* g_xh_h = nullptr;
static size_t g_xh_h_cap = 0;
static int g_gemm_wmma_on = 0;  // set from the arch table / NCX_WMMA_GEMM

template <typename OutT>
static bool gemm_q8_w_launch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, OutT* y, cudaStream_t st) {
    if (!g_gemm_wmma_on || M <= 8 || (K % NCX_GEMM_KT) != 0 || (N % 16) != 0) return false;
    static const bool use_i8_trunk = (std::getenv("NCX_TRUNK_I8") != nullptr && std::atoi(std::getenv("NCX_TRUNK_I8")) != 0);
    if (use_i8_trunk) {
        const size_t need_q = (size_t)M * K * sizeof(int8_t);
        const size_t need_s = (size_t)M * (K >> 7) * sizeof(float);
        if (need_q > g_xq_i8_cap) {
            if (g_xq_i8) cudaFree(g_xq_i8);
            g_xq_i8 = nullptr; g_xq_i8_cap = 0;
            if (cudaMalloc(&g_xq_i8, need_q) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            g_xq_i8_cap = need_q;
        }
        if (need_s > g_xsc_i8_cap) {
            if (g_xsc_i8) cudaFree(g_xsc_i8);
            g_xsc_i8 = nullptr; g_xsc_i8_cap = 0;
            if (cudaMalloc(&g_xsc_i8, need_s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            g_xsc_i8_cap = need_s;
        }
        k_xprep_i8<<<dim3((K / 128 + 7) / 8, M), 256, 0, st>>>(x, K, fwht ? 1 : 0, g_xq_i8, g_xsc_i8);
        static const int gv = std::getenv("NCX_GEMM_V") ? std::atoi(std::getenv("NCX_GEMM_V")) : 0;
        if (gv == 1)      k_gemm_q8_i8_v1<OutT><<<dim3((N + 127) / 128, (M + 127) / 128), 256, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else if (gv == 4) k_gemm_q8_i8_v4<OutT><<<dim3((N + 127) / 128, (M + 127) / 128), 512, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else if (gv == 6) k_gemm_q8_i8_v6<OutT, 64><<<dim3((M + 63) / 64, (N + 255) / 256), 512, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else if (gv == 7) k_gemm_q8_i8_v6<OutT, 128><<<dim3((M + 127) / 128, (N + 127) / 128), 512, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else if (gv == 8) k_gemm_q8_i8_v4s<OutT><<<dim3((M + 127) / 128, (N + 127) / 128), 512, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else if (gv == 5) k_gemm_q8_i8_v5<OutT><<<dim3((N + 127) / 128, (M + 63) / 64), 256, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        else              k_gemm_q8_i8<OutT><<<dim3((N + 127) / 128, (M + 127) / 128), 256, 0, st>>>(q, sc, g_xq_i8, g_xsc_i8, M, N, K, y);
        return true;
    }
    const size_t need = (size_t)M * K * sizeof(_Float16);
    if (need > g_xh_h_cap) {
        if (g_xh_h) cudaFree(g_xh_h);
        g_xh_h = nullptr;
        g_xh_h_cap = 0;
        if (cudaMalloc(&g_xh_h, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_xh_h_cap = need;
    }
    k_xprep_h<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, g_xh_h);
    k_gemm_q8_w<OutT><<<dim3((N + 127) / 128, (M + NCX_GEMM_MT - 1) / NCX_GEMM_MT), 256, 0, st>>>(q, sc, g_xh_h, M, N, K, y);
    return true;
}
void set_gemm_wmma(bool on) { g_gemm_wmma_on = on ? 1 : 0; }
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st) {
    return gemm_q8_w_launch<__nv_bfloat16>(q, sc, x, M, N, K, fwht, y, st);
}
