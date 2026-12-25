// ncx_expert_big_hip.inc - gfx12 / gfx11 INT8 WMMA experts for big prefill groups (NCX_GRP_I8=3).
//   k_xb_w1a   w1 (4096 x 768) for up to 16 * NT pairs of one expert, then the clamped relu^2, the optional FWHT and the int8 quantisation of the
//              activation, all in the same work group: the 16 KiB of float hidden state per pair never leave the registers / LDS.
//   k_xb_w2    w2 (768 x 4096) on those int8 activations.
// One weight decode feeds NT 16-pair tiles. The arithmetic (operation order included) is the one of k_expert_w1_i8 / k_expert_w1_mx_i8 / k_expert_act8_i8 / k_expert_w2_i8 / k_expert_w2_mx_i8,
// so the results are bit-identical to them. a8 / asc rows are indexed by the position in `order`.
#ifdef XB_NV
#define XB_VGPR __attribute__((amdgpu_num_vgpr(XB_NV)))
#else
#define XB_VGPR
#endif
#ifndef XB_NT
#define XB_NT 4  // 16-pair tiles per work item: 8 needs more registers than it saves weight reads (fewer groups in flight)
#endif
#if defined(NCX_I8_WMMA)
template <int M> __device__ __forceinline__ float xb_xor16(float v) {  // value of lane ^ M inside the 16-lane row
    constexpr uint32_t lo = M == 1 ? 0x67452301u : M == 2 ? 0x54761032u : M == 4 ? 0x32107654u : 0xFEDCBA98u;
    constexpr uint32_t hi = M == 1 ? 0xEFCDAB89u : M == 2 ? 0xDCFE98BAu : M == 4 ? 0xBA98FEDCu : 0x76543210u;
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlane16(u, u, lo, hi, false, false));
}
template <int M> __device__ __forceinline__ float xb_bfly(float v, int n) {
    const float o = xb_xor16<M>(v);
    return (n & M) ? (o - v) : (v + o);
}
struct XbW { uint32_t aa[8]; uint32_t bb[8]; float sc[1]; };  // raw weights of one 128-column step
template <bool MX> __device__ __forceinline__ void xb_load(int code, const uint8_t* __restrict__ base, int rows, int K, int row, int step, int hh, XbW& w) {
    const int sbi = step >> 1, kg = step & 1;
    if constexpr (MX) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(base + (size_t)row * (K >> 1) + (size_t)sbi * 128 + (size_t)(16 * kg + hh) * 4);
        #pragma unroll
        for (int t = 0; t < 8; ++t) w.aa[t] = p0[2 * t];
        w.bb[0] = *reinterpret_cast<const uint32_t*>(base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)step * 4);  // the 4 ue8m0 scales
    } else {
        const int lane0 = 16 * kg + hh;
        const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)sb_bytes(code);
        w.sc[0] = ld_half_le(sb) * ((float)sb[2 + (lane0 >> 3)] * (1.0f / 255.0f));
        const uint8_t* p16 = sb + 6 + 32 * kg;
        #pragma unroll
        for (int t = 0; t < 8; ++t) w.aa[t] = *reinterpret_cast<const uint16_t*>(p16 + (2 * t + hh) * 2);
        if (code != DC_E8P) {
            const uint8_t* p8 = sb + 70 + 16 * kg;
            #pragma unroll
            for (int t = 0; t < 8; ++t) w.bb[t] = (uint32_t)p8[2 * t + hh];
        }
    }
}
#define XB_FENCE() asm volatile("" ::: "memory")  // keeps the LDS loads of a tile next to its WMMAs (hoisting them all spills)
// MXFP4: 8 nibbles -> two words of signed int8 = 2 x value << sh, in the byte order 0 2 4 6 | 1 3 5 7 (the staged activations are permuted alike, see xb_perm).
struct XbTab { uint32_t plo, phi, nlo, nhi; };
__device__ __forceinline__ XbTab xb_tab(uint32_t sh) {
    XbTab t;
    t.plo = 0x03020100u << sh; t.phi = 0x0C080604u << sh;                                      // at most 12 << 3 = 96: no carry between the bytes
    t.nlo = (0x80808080u - t.plo) ^ 0x80808080u; t.nhi = (0x80808080u - t.phi) ^ 0x80808080u;  // per-byte negation
    return t;
}
__device__ __forceinline__ uint32_t xb_dec4(uint32_t nb, const XbTab& t) {  // one nibble per byte
    const uint32_t sel = nb & 0x07070707u;
    const uint32_t m = __builtin_amdgcn_perm(0u, 0u, ((nb >> 3) & 0x01010101u) | 0x0C0C0C0Cu);  // selector 12 = 0x00, 13 = 0xFF
    const uint32_t p = __builtin_amdgcn_perm(t.phi, t.plo, sel), g = __builtin_amdgcn_perm(t.nhi, t.nlo, sel);
    return (m & g) | (~m & p);
}
__device__ __forceinline__ uint4 xb_perm(uint4 v) {
    return make_uint4(__builtin_amdgcn_perm(v.y, v.x, 0x06040200u), __builtin_amdgcn_perm(v.y, v.x, 0x07050301u),
                      __builtin_amdgcn_perm(v.w, v.z, 0x06040200u), __builtin_amdgcn_perm(v.w, v.z, 0x07050301u));
}
// acc[pt] += scale * (act tile pt) x weights for one 128-column step.
// MXFP4 has one power-of-two scale per 32 columns: when the four exponents of a row differ by at most 3 (99.98 % of the pack) they are folded into the int8 weights,
// the whole step accumulates in int32 and is converted once. Every intermediate of the float version is exact as well (< 24 bits), so both round identically.
template <bool MX, int NT> __device__ __forceinline__ void xb_step(int code, const XbW& w, const uint2* __restrict__ s_e8p, const int8_t (*xs)[144], const float* xss, int cnt, int n, int hh,
                                                                   ncx_f8 (&acc)[NT]) {
    ncx_gi8_v2i d0[4], d1[4];
    float wsc = 0.f;
    bool slow = false;
    if constexpr (MX) {
        const uint32_t q = w.bb[0], e0 = q & 255u, e1 = (q >> 8) & 255u, e2 = (q >> 16) & 255u, e3 = q >> 24;
        const uint32_t mn = min(min(e0, e1), min(e2, e3)), mx = max(max(e0, e1), max(e2, e3));
        slow = __ballot_sync(0xffffffffu, mx - mn > 3u) != 0;
        const uint32_t e[4] = {e0, e1, e2, e3};
        wsc = 0.5f * ue8m0_f((int)mn);
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            const XbTab t = xb_tab(slow ? 0u : e[tp] - mn);
            const uint32_t a0 = w.aa[2 * tp], a1 = w.aa[2 * tp + 1];
            d0[tp][0] = (int32_t)xb_dec4(a0, t); d0[tp][1] = (int32_t)xb_dec4(a0 >> 4, t);
            d1[tp][0] = (int32_t)xb_dec4(a1, t); d1[tp][1] = (int32_t)xb_dec4(a1 >> 4, t);
        }
    } else {
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            SbRaw r0, r1;
            r0.eff = r1.eff = w.sc[0];
            r0.a = w.aa[2 * tp]; r1.a = w.aa[2 * tp + 1];
            if (code == DC_E8P) {
                const uint2 t0 = s_e8p[r0.a & 255u], t1 = s_e8p[r1.a & 255u];
                r0.b = t0.x; r0.c = t0.y; r1.b = t1.x; r1.c = t1.y;
            } else { r0.b = w.bb[2 * tp]; r1.b = w.bb[2 * tp + 1]; }
            float w0, w1;
            sb_decode8_i8(code, r0, d0[tp], w0);
            sb_decode8_i8(code, r1, d1[tp], w1);
            if (tp == 0) wsc = w0;
        }
    }
    ncx_i8_frag b0[4], b1[4];
    #pragma unroll
    for (int tp = 0; tp < 4; ++tp) { b0[tp] = ncx_i8_b(d0[tp], hh); b1[tp] = ncx_i8_b(d1[tp], hh); }
    if constexpr (MX) if (slow) {
        #pragma unroll
        for (int pt = 0; pt < NT; ++pt) {
            XB_FENCE();
            if (cnt <= 16 * pt) break;
            ncx_f8 f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int tp = 0; tp < 4; ++tp) { XB_FENCE(); i8_pair_wmma_f32(xs, b0[tp], b1[tp], 0.5f * ue8m0_f((int)((w.bb[0] >> (8 * tp)) & 255u)), tp, pt, n, hh, f); }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[pt][i] = fmaf(f[i], xss[16 * pt + ncx_i8_tok(i, hh)], acc[pt][i]);
        }
        return;
    }
    #pragma unroll
    for (int pt = 0; pt < NT; ++pt) {
        XB_FENCE();
        if (cnt <= 16 * pt) break;
        ncx_gi8_v8i ia = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) { XB_FENCE(); i8_pair_wmma_i32(xs, b0[tp], b1[tp], tp, pt, n, hh, ia); }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[pt][i] = fmaf((float)ia[i], wsc * xss[16 * pt + ncx_i8_tok(i, hh)], acc[pt][i]);
    }
}
#endif

#ifndef XB_PRE
#define XB_PRE MX  // load the weights of the next step before the maths of this one (helps MXFP4 only)
#endif
template <bool MX, int NT>
XB_VGPR __global__ void __launch_bounds__(512, 1) k_xb_w1a(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                   const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ act8, const float* __restrict__ act_sc,
                                                   const uint8_t* __restrict__ e8p, int K10, int T_tok, float clamp_scale, int8_t* __restrict__ a8, float* __restrict__ asc) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 4096, COLS = 768, NSTEP = 6, NP = 16 * NT, NL = NT / 4;
    static_assert(NT >= 4 && NT % 4 == 0, "NT");
    __shared__ __align__(16) int8_t xs[2][NP][144];
    __shared__ float xss[2][NP];
    __shared__ __align__(8) uint2 s_e8p[MX ? 1 : 256];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if ((d.c1 == DC_MX) != MX) return;
    const int cnt = wl_c[it], s0 = wl_s[it], tid = threadIdx.x;
    if constexpr (!MX) if (d.c1 == DC_E8P && tid < 256) s_e8p[tid] = reinterpret_cast<const uint2*>(e8p)[tid];
    const int warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 256, row = r0 + warp * 16 + n;
    const int tok_off = (d.flags & 1) ? T_tok : 0;
    // staging: every thread owns 16 bytes of NL activation rows; the first NP threads own one row scale each
    const int8_t* ap[NL];
    #pragma unroll
    for (int q = 0; q < NL; ++q) {
        const int ar = q * 64 + (tid >> 3);
        ap[q] = act8 + (size_t)(ar < cnt ? tok_off + order[s0 + ar] / K10 : 0) * COLS + (tid & 7) * 16;
    }
    const float* sp = act_sc + (size_t)(tid < cnt ? tok_off + order[s0 + tid] / K10 : 0) * NSTEP;
    auto stage = [&](int b, const uint4 (&v)[NL], float s) {
        #pragma unroll
        for (int q = 0; q < NL; ++q) *reinterpret_cast<uint4*>(&xs[b][q * 64 + (tid >> 3)][(tid & 7) * 16]) = MX ? xb_perm(v[q]) : v[q];
        if (tid < NP) xss[b][tid] = tid < cnt ? s : 0.f;
        __syncthreads();
    };
    ncx_f8 acc[NT];
    #pragma unroll
    for (int pt = 0; pt < NT; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    XbW w;
    {
        uint4 v[NL];
        #pragma unroll
        for (int q = 0; q < NL; ++q) v[q] = *reinterpret_cast<const uint4*>(ap[q]);
        xb_load<MX>(d.c1, d.base, ROWS, COLS, row, 0, hh, w);
        stage(0, v, *sp);
    }
    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1;
        const bool more = step + 1 < NSTEP;
        uint4 nv[NL];
        float ns = 0.f;
        XbW nw;
        if (more) {
            #pragma unroll
            for (int q = 0; q < NL; ++q) nv[q] = *reinterpret_cast<const uint4*>(ap[q] + (step + 1) * 128);
            ns = sp[step + 1];
            if (XB_PRE) xb_load<MX>(d.c1, d.base, ROWS, COLS, row, step + 1, hh, nw);
        }
        if (!XB_PRE && step) xb_load<MX>(d.c1, d.base, ROWS, COLS, row, step, hh, w);
        xb_step<MX, NT>(d.c1, w, s_e8p, xs[cur], xss[cur], cnt, n, hh, acc);
        if (more) { stage(cur ^ 1, nv, ns); if (XB_PRE) w = nw; }
    }
    // activation: acc[pt][i] is w1 output `row` of pair 16 pt + 8 hh + i. Two tiles at a time are turned around through the LDS of the activation tiles.
    const bool fw = (d.flags & 2) != 0;
    const float inv_clamp = 1.0f / clamp_scale;
    float* const bx = reinterpret_cast<float*>(&xs[0][0][0]);  // [2 tiles][16 pairs][256 rows]
    const int vp = warp, blk = hh;                             // after the exchange a half wave owns one 128-block of one pair
    constexpr int TR = (int)sizeof(xs) >= 32768 ? 2 : 1;       // tiles per round
    #pragma unroll 1
    for (int p2 = 0; p2 < NT; p2 += TR) {
        if (cnt <= 16 * p2) break;
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < TR; ++q) {
            if (q && cnt <= 16 * (p2 + 1)) break;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float c = clamp_scale * tanhf(acc[p2 + q][i] * inv_clamp), r = c > 0.f ? c : 0.f;
                float v = __fmul_rn(r, r);  // act_relu2(); the launcher checks that clamp_scale is a power of two, so the reciprocal is exact
                if (fw) { v = xb_bfly<1>(v, n); v = xb_bfly<2>(v, n); v = xb_bfly<4>(v, n); v = xb_bfly<8>(v, n); }
                bx[((q * 16 + ncx_i8_tok(i, hh)) * 256) + warp * 16 + n] = v;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < TR; ++q) {
            const int m = 16 * (p2 + q) + vp;
            if (q && cnt <= 16 * (p2 + 1)) break;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = bx[(q * 16 + vp) * 256 + blk * 128 + 16 * j + n];
            if (fw) {
                #pragma unroll
                for (int len = 1; len < 8; len <<= 1)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (!(j & len)) { const float a = v[j], b = v[j | len]; v[j] = a + b; v[j | len] = a - b; }
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] *= 0.08838834764831845f;  // 1/sqrt(128)
            }
            float mx = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
            mx = fmaxf(mx, xb_xor16<8>(mx)); mx = fmaxf(mx, xb_xor16<4>(mx)); mx = fmaxf(mx, xb_xor16<2>(mx)); mx = fmaxf(mx, xb_xor16<1>(mx));
            const float sc = (mx > 0.f) ? (mx * (1.0f / 127.0f)) : 0.f;
            const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
            if (m >= cnt) continue;
            if (n == 0) asc[(size_t)(s0 + m) * 32 + blockIdx.x * 2 + blk] = sc;
            // gather 4 consecutive bytes per lane: bytes of rows j = 0..3 (4..7) of lanes n & ~3 .. n | 3, transposed inside the quad
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t u = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int q8 = __float2int_rn(v[4 * g + j] * inv);
                    q8 = q8 > 127 ? 127 : (q8 < -127 ? -127 : q8);
                    u |= ((uint32_t)q8 & 0xFFu) << (8 * j);
                }
                // 4 x 4 byte transpose over the lanes n & 3
                const uint32_t o1 = __float_as_uint(xb_xor16<1>(__uint_as_float(u)));
                u = (n & 1) ? (((o1 >> 8) & 0x00FF00FFu) | (u & 0xFF00FF00u)) : ((u & 0x00FF00FFu) | ((o1 & 0x00FF00FFu) << 8));
                const uint32_t o2 = __float_as_uint(xb_xor16<2>(__uint_as_float(u)));
                u = (n & 2) ? ((o2 >> 16) | (u & 0xFFFF0000u)) : ((u & 0x0000FFFFu) | (o2 << 16));
                *reinterpret_cast<uint32_t*>(&a8[(size_t)(s0 + m) * 4096 + r0 + blk * 128 + 16 * (4 * g + (n & 3)) + (n & ~3)]) = u;
            }
        }
    }
#endif
}

template <bool MX, int NT>
XB_VGPR __global__ void __launch_bounds__(512, 1) k_xb_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                  const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ a8, const float* __restrict__ asc,
                                                  const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_I8_WMMA)
    constexpr int ROWS = 768, COLS = 4096, NSTEP = 32, NP = 16 * NT, NL = NT / 4;
    __shared__ __align__(16) int8_t xs[2][NP][144];
    __shared__ float xss[2][NP];
    __shared__ __align__(8) uint2 s_e8p[MX ? 1 : 256];
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if ((d.c2 == DC_MX) != MX) return;
    const int cnt = wl_c[it], s0 = wl_s[it], tid = threadIdx.x;
    if constexpr (!MX) if (d.c2 == DC_E8P && tid < 256) s_e8p[tid] = reinterpret_cast<const uint2*>(e8p)[tid];
    const int warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int row = blockIdx.x * 256 + warp * 16 + n;
    const uint8_t* base = d.base + d.w2off;
    const int8_t* ap = a8 + (size_t)(s0 + (tid >> 3)) * COLS + (tid & 7) * 16;
    const float* sp = asc + (size_t)(s0 + (tid < cnt ? tid : 0)) * NSTEP;
    auto fetch = [&](int step, uint4 (&v)[NL], float& s) {
        #pragma unroll
        for (int q = 0; q < NL; ++q) v[q] = (q * 64 + (tid >> 3) < cnt) ? *reinterpret_cast<const uint4*>(ap + (size_t)q * 64 * COLS + step * 128) : make_uint4(0u, 0u, 0u, 0u);
        s = sp[step];
    };
    auto stage = [&](int b, const uint4 (&v)[NL], float s) {
        #pragma unroll
        for (int q = 0; q < NL; ++q) *reinterpret_cast<uint4*>(&xs[b][q * 64 + (tid >> 3)][(tid & 7) * 16]) = MX ? xb_perm(v[q]) : v[q];
        if (tid < NP) xss[b][tid] = tid < cnt ? s : 0.f;
        __syncthreads();
    };
    ncx_f8 acc[NT];
    #pragma unroll
    for (int pt = 0; pt < NT; ++pt) acc[pt] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    XbW w;
    {
        uint4 v[NL];
        float s;
        fetch(0, v, s);
        xb_load<MX>(d.c2, base, ROWS, COLS, row, 0, hh, w);
        stage(0, v, s);
    }
    #pragma unroll 1
    for (int step = 0; step < NSTEP; ++step) {
        const int cur = step & 1;
        const bool more = step + 1 < NSTEP;
        uint4 nv[NL];
        float ns = 0.f;
        XbW nw;
        if (more) {
            fetch(step + 1, nv, ns);
            if (XB_PRE) xb_load<MX>(d.c2, base, ROWS, COLS, row, step + 1, hh, nw);
        }
        if (!XB_PRE && step) xb_load<MX>(d.c2, base, ROWS, COLS, row, step, hh, w);
        xb_step<MX, NT>(d.c2, w, s_e8p, xs[cur], xss[cur], cnt, n, hh, acc);
        if (more) { stage(cur ^ 1, nv, ns); if (XB_PRE) w = nw; }
    }
    #pragma unroll
    for (int pt = 0; pt < NT; ++pt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = pt * 16 + ncx_i8_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + row] = acc[pt][i];
        }
    }
#endif
}
