// qwen4_kernels.metal — Metal kernels for Qwen4-35B-A3B (qwen4_gpu.h): one chunk of S tokens per
// call, S = 1 for decode. float32 accumulation throughout (parity with the CPU reference and the oracle).
// Token t of a chunk sits at absolute position pos0 + t. Grids put the token index in y unless noted.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16f(ushort v) { return as_type<float>(uint(v) << 16); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x / (1.0f + exp(-x)); }

// ---------------------------------------------------------------------------------------------
// Dequantised matrix products. MLX affine quantisation: rows of packed little-endian LSB-first bit
// fields, group size 64, bf16 scale and bias per group: w = q * s + b. One SIMD group per output
// row, 8 rows per threadgroup, T tokens per SIMD group (the weights are read once per T tokens).
// A "unit" is 8 consecutive weights (BITS bytes).
//
// Dense:     grid (ceil(out / 8), ceil(n_tok / T)); X row t at t * x_stride, Y row t at t * y_stride.
// Segmented: grid (ceil(out / 8), n_seg, max tiles); segment e (an expert slot in the staging
//            buffer) covers idx[off .. off + n) from seg[3e], seg[3e + 1]; its weights are in staging slot
//            seg[3e + 2] (W + slot * w_stride bytes, scales/biases + slot * sb_stride); entry id reads X
//            row id / in_div and writes Y row id.

struct MMArgs {
    uint out_dim, in_dim, n_tok;
    uint x_stride, y_stride;
    uint w_stride, sb_stride;
    uint in_div, segmented;
};

template <int BITS> inline void unpack8(device const uchar *p, thread float *q);
inline void unpack8_5(device const uchar *row, uint o, thread float *q);

template <> inline void unpack8<8>(device const uchar *p, thread float *q) {
    uint a = *(device const uint *)p, b = *(device const uint *)(p + 4);
    q[0] = a & 255; q[1] = (a >> 8) & 255; q[2] = (a >> 16) & 255; q[3] = a >> 24;
    q[4] = b & 255; q[5] = (b >> 8) & 255; q[6] = (b >> 16) & 255; q[7] = b >> 24;
}

template <> inline void unpack8<5>(device const uchar *, thread float *) {}

template <> inline void unpack8<4>(device const uchar *p, thread float *q) {
    uint a = *(device const uint *)p;
    for (int i = 0; i < 8; i++) q[i] = (a >> (4 * i)) & 15;
}

// 5-bit units are 5 bytes: two aligned word loads (rows start 4-byte aligned; reading up to 3 bytes
// past a row's end stays inside the buffer).
inline void unpack8_5(device const uchar *row, uint o, thread float *q) {
    device const uint *wp = (device const uint *)(row + (o & ~3u));
    const ulong v = ((ulong(wp[1]) << 32) | ulong(wp[0])) >> ((o & 3u) * 8);
    for (int i = 0; i < 8; i++) q[i] = (v >> (5 * i)) & 31;
}

template <int BITS, int T>
kernel void mm_q(device const uchar *W [[buffer(0)]], device const ushort *S [[buffer(1)]],
                 device const ushort *B [[buffer(2)]], device const float *X [[buffer(3)]],
                 device float *Y [[buffer(4)]], constant MMArgs &a [[buffer(5)]],
                 device const int *seg [[buffer(6)]], device const int *idx [[buffer(7)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 8 + sg;
    if (row >= a.out_dim) return;
    const uint units = a.in_dim / 8, ng = a.in_dim / 64;
    uint t0, nt, base = 0, e = 0;
    if (a.segmented) {
        const uint sgi = tg.y, off = seg[3 * sgi], n = seg[3 * sgi + 1];
        e = seg[3 * sgi + 2];  // staging slot
        t0 = tg.z * T;
        if (t0 >= n) return;
        nt = min(uint(T), n - t0);
        base = off + t0;
    } else {
        t0 = tg.y * T;
        if (t0 >= a.n_tok) return;
        nt = min(uint(T), a.n_tok - t0);
    }
    uint xo[T], yo[T];
    for (int j = 0; j < T; j++) {
        const uint jj = min(uint(j), nt - 1);  // a short tile repeats its last token (not written)
        if (a.segmented) {
            const uint id = uint(idx[base + jj]);
            xo[j] = (id / a.in_div) * a.x_stride, yo[j] = id * a.y_stride;
        } else {
            xo[j] = (t0 + jj) * a.x_stride, yo[j] = (t0 + jj) * a.y_stride;
        }
    }
    device const uchar *w = W + (ulong)e * a.w_stride + (ulong)row * (a.in_dim * BITS / 8);
    device const ushort *s = S + (ulong)e * a.sb_stride + (ulong)row * ng;
    device const ushort *b = B + (ulong)e * a.sb_stride + (ulong)row * ng;
    float acc[T];
    for (int j = 0; j < T; j++) acc[j] = 0;
    for (uint u = lane; u < units; u += 32) {
        float q[8];
        if (BITS == 5) unpack8_5(w, u * 5, q);
        else unpack8<BITS>(w + u * BITS, q);
        const float4 q0 = float4(q[0], q[1], q[2], q[3]), q1 = float4(q[4], q[5], q[6], q[7]);
        const float sc = bf16f(s[u / 8]), bi = bf16f(b[u / 8]);
        for (int j = 0; j < T; j++) {
            device const float *x = X + xo[j] + u * 8;
            const float4 x0 = *(device const float4 *)x, x1 = *(device const float4 *)(x + 4);
            acc[j] += sc * (dot(q0, x0) + dot(q1, x1)) + bi * ((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w));
        }
    }
    for (int j = 0; j < T; j++) {
        const float v = simd_sum(acc[j]);
        if (lane == 0 && uint(j) < nt) Y[yo[j] + row] = v;
    }
}

#define MM_INST(BITS, T)                                                                                     \
    template [[host_name("mm_q" #BITS "_t" #T)]] kernel void mm_q<BITS, T>(                                 \
        device const uchar *, device const ushort *, device const ushort *, device const float *, device float *, \
        constant MMArgs &, device const int *, device const int *, uint3, uint, uint);
MM_INST(4, 1) MM_INST(5, 1) MM_INST(8, 1)
MM_INST(4, 16) MM_INST(5, 16) MM_INST(8, 16)

// Prefill GEMM, same arguments and segment scheme as mm_q: a threadgroup of 128 threads computes a
// tile of 64 output rows x TT tokens. Each step dequantises 32 columns of the tile's weights into
// threadgroup memory (w = q * s + b, float) next to the matching 32 columns of X (transposed), then
// every SIMD group multiplies its 8x8 blocks with float32 simdgroup matrices. Accumulation stays
// float32, in column order, independent of which tokens share the tile.
// Dense: grid (ceil(out / 64), ceil(n_tok / TT)); segmented: (ceil(out / 64), n_seg, max tiles).
template <int BITS, int TT>
kernel void mm_g(device const uchar *W [[buffer(0)]], device const ushort *S [[buffer(1)]],
                 device const ushort *B [[buffer(2)]], device const float *X [[buffer(3)]],
                 device float *Y [[buffer(4)]], constant MMArgs &a [[buffer(5)]],
                 device const int *seg [[buffer(6)]], device const int *idx [[buffer(7)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int R = 64, KS = 32, WS = KS + 4, XS = TT + 4;
    constexpr int SGT = TT >= 32 ? 2 : 1, SGR = 4 / SGT, RS = R / SGR, NA = RS / 8, TS = TT / SGT, NB = TS / 8;
    constexpr int TPT = 128 / TT, KPER = KS / TPT;  // X loader
    constexpr int NW = R * WS + KS * XS, NO = R * TT;
    threadgroup float smem[NW > NO ? NW : NO];
    threadgroup float *wt = smem;            // weights [r][k]; afterwards the output tile [r][t]
    threadgroup float *xs = smem + R * WS;   // X transposed [k][t]
    const uint row0 = tg.x * R;
    uint t0, nt, base = 0, e = 0;
    if (a.segmented) {
        const uint sgi = tg.y, off = seg[3 * sgi], n = seg[3 * sgi + 1];
        e = seg[3 * sgi + 2];  // staging slot
        t0 = tg.z * TT;
        if (t0 >= n) return;
        nt = min(uint(TT), n - t0);
        base = off + t0;
    } else {
        t0 = tg.y * TT;
        if (t0 >= a.n_tok) return;
        nt = min(uint(TT), a.n_tok - t0);
    }
    const uint ng = a.in_dim / 64;
    // This thread's weight row and 16 columns, and its X token and KPER columns.
    const uint wr = tid >> 1, wk = (tid & 1) * 16, grow = row0 + wr;
    const bool wvalid = grow < a.out_dim;
    device const uchar *w = W + (ulong)e * a.w_stride + (ulong)(wvalid ? grow : 0) * (a.in_dim * BITS / 8);
    device const ushort *s = S + (ulong)e * a.sb_stride + (ulong)(wvalid ? grow : 0) * ng;
    device const ushort *b = B + (ulong)e * a.sb_stride + (ulong)(wvalid ? grow : 0) * ng;
    const uint xt = tid / TPT, xk = (tid % TPT) * KPER, jj = min(xt, nt - 1);
    const ulong xoff = a.segmented ? (ulong)(uint(idx[base + jj]) / a.in_div) * a.x_stride : (ulong)(t0 + jj) * a.x_stride;
    const uint sr = sg % SGR, st = sg / SGR;
    simdgroup_float8x8 acc[NA][NB];
    for (int i = 0; i < NA; i++)
        for (int j = 0; j < NB; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < a.in_dim; k0 += KS) {
        const float sc = wvalid ? bf16f(s[k0 / 64]) : 0.0f, bi = wvalid ? bf16f(b[k0 / 64]) : 0.0f;
        for (uint uu = 0; uu < 2; uu++) {
            const uint u = (k0 + wk) / 8 + uu;
            float q[8];
            if (BITS == 5) unpack8_5(w, u * 5, q);
            else unpack8<BITS>(w + u * BITS, q);
            for (int j = 0; j < 8; j++) wt[wr * WS + wk + uu * 8 + j] = q[j] * sc + bi;
        }
        for (uint j = 0; j < KPER; j += 4) {
            const float4 v = *(device const float4 *)(X + xoff + k0 + xk + j);
            xs[(xk + j) * XS + xt] = v.x, xs[(xk + j + 1) * XS + xt] = v.y;
            xs[(xk + j + 2) * XS + xt] = v.z, xs[(xk + j + 3) * XS + xt] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < KS; kk += 8) {
            simdgroup_float8x8 A[NA], Bm[NB];
            for (int i = 0; i < NA; i++) simdgroup_load(A[i], wt + (sr * RS + i * 8) * WS + kk, WS);
            for (int j = 0; j < NB; j++) simdgroup_load(Bm[j], xs + kk * XS + st * TS + j * 8, XS);
            for (int i = 0; i < NA; i++)
                for (int j = 0; j < NB; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < NA; i++)
        for (int j = 0; j < NB; j++) simdgroup_store(acc[i][j], wt + (sr * RS + i * 8) * TT + st * TS + j * 8, TT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < uint(R * TT); i += 128) {
        const uint r = i % R, t = i / R;
        if (t < nt && row0 + r < a.out_dim) {
            const ulong yo = a.segmented ? (ulong)uint(idx[base + t]) * a.y_stride : (ulong)(t0 + t) * a.y_stride;
            Y[yo + row0 + r] = wt[r * TT + t];
        }
    }
}

#define MG_INST(BITS, TT)                                                                                    \
    template [[host_name("mm_g" #BITS "_t" #TT)]] kernel void mm_g<BITS, TT>(                               \
        device const uchar *, device const ushort *, device const ushort *, device const float *, device float *, \
        constant MMArgs &, device const int *, device const int *, uint3, uint, uint);
MG_INST(4, 16) MG_INST(5, 16) MG_INST(8, 16)
MG_INST(4, 32) MG_INST(5, 32) MG_INST(8, 32)
MG_INST(4, 64) MG_INST(5, 64) MG_INST(8, 64)

// Keep-warm (opt-in, --keep-warm): a dependent FMA chain on 32 threads, submitted back to back on a
// second queue, so the GPU never looks idle to the power governor during the engine's per-layer CPU
// hand-offs. Measured alone, decode drops to ~17 tok/s on an M2 Max as the GPU clocks down; with
// this running, ~27 tok/s.
kernel void keep_warm(device float *o [[buffer(0)]], constant int &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = i;
    for (int k = 0; k < n; k++) x = fma(x, 1.0000001f, 0.5f);
    o[i] = x;
}

// float32 matrix [out][in] times x for each token (router). Grid (ceil(out / 8), S).
kernel void mm_f32(device const float *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint2 &dims [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 8 + sg, in = dims.y, t = tg.y;
    if (row >= dims.x) return;
    device const float4 *w = (device const float4 *)(W + (ulong)row * in);
    device const float4 *xv = (device const float4 *)(x + (ulong)t * in);
    float acc = 0;
    for (uint i = lane; i < in / 4; i += 32) acc += dot(w[i], xv[i]);
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)t * dims.x + row] = acc;
}

// ---------------------------------------------------------------------------------------------
// Reductions

// Sum over a 256-thread threadgroup; every thread gets the result.
inline float tg_sum256(float v, threadgroup float *tmp, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0;
    for (uint i = 0; i < 8; i++) r += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// RMSNorm of groups of D: out[g*out_stride + j] = in[g*in_stride + j] * r * w[(g % w_mod)*D + j].
// One 256-thread threadgroup per group (grid x).
struct NormArgs {
    uint D, in_stride, out_stride, w_mod;
    float eps;
};

kernel void rms_norm_groups(device const float *in [[buffer(0)]], device const float *w [[buffer(1)]],
                            device float *out [[buffer(2)]], constant NormArgs &a [[buffer(3)]],
                            uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    device const float *x = in + (ulong)g * a.in_stride;
    float ss = 0;
    for (uint j = tid; j < a.D; j += 256) ss += x[j] * x[j];
    ss = tg_sum256(ss, tmp, lane, sg);
    const float r = rsqrt(ss / a.D + a.eps);
    device const float *wg = w + (ulong)(g % a.w_mod) * a.D;
    for (uint j = tid; j < a.D; j += 256) out[(ulong)g * a.out_stride + j] = x[j] * r * wg[j];
}

// ---------------------------------------------------------------------------------------------
// Gated residual (hyper-connections), hc streams of width D.

// t[j] = silu(down[j] / hc) for j < lr; inject[s] = 2 sigmoid(down[lr + s] / hc). Threads (lr + hc, S).
struct PremixArgs {
    uint lr, hc, combine, nd;
};

kernel void hc_premix(device const float *down [[buffer(0)]], device float *t [[buffer(1)]],
                      device float *inject [[buffer(2)]], constant PremixArgs &a [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y, lr = a.lr, hc = a.hc;
    device const float *dn = down + (ulong)tok * a.nd;
    if (i < lr) t[(ulong)tok * lr + i] = silu(dn[i] / float(hc));
    else if (a.combine && i < lr + hc) inject[(ulong)tok * hc + i - lr] = 2.0f * sigm(dn[i] / float(hc));
}

// x[j] = mean over s of sigmoid(wup[s*D + j]) * n[s*D + j]. Threads (D, S).
kernel void hc_mix(device const float *wup [[buffer(0)]], device const float *n [[buffer(1)]],
                   device float *x [[buffer(2)]], constant uint2 &a [[buffer(3)]],  // D, hc
                   uint2 gid [[thread_position_in_grid]]) {
    const uint D = a.x, hc = a.y, j = gid.x;
    if (j >= D) return;
    const ulong o = (ulong)gid.y * hc * D;
    float acc = 0;
    for (uint s = 0; s < hc; s++) acc += sigm(wup[o + s * D + j]) * n[o + s * D + j];
    x[(ulong)gid.y * D + j] = acc / float(hc);
}

// h[s*D + j] += inject[s] * y[j]. Threads (hc * D, S).
kernel void hc_inject(device float *h [[buffer(0)]], device const float *y [[buffer(1)]],
                      device const float *inject [[buffer(2)]], constant uint2 &a [[buffer(3)]],  // D, hc
                      uint2 gid [[thread_position_in_grid]]) {
    const uint D = a.x, hc = a.y, i = gid.x, t = gid.y;
    if (i >= D * hc) return;
    h[(ulong)t * hc * D + i] += inject[t * hc + i / D] * y[(ulong)t * D + i % D];
}

// dst[r*dst_stride + c] = src[r*src_stride + c]. Threads (cols, rows).
kernel void copy_rows(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                      constant uint3 &a [[buffer(2)]],  // cols, src_stride, dst_stride
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < a.x) dst[(ulong)gid.y * a.z + gid.x] = src[(ulong)gid.y * a.y + gid.x];
}

// The same into a float16 destination (float16 V caches).
kernel void copy_rows_h(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                        constant uint3 &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < a.x) dst[(ulong)gid.y * a.z + gid.x] = half(src[(ulong)gid.y * a.y + gid.x]);
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet

// Depthwise causal conv over [state (K-1 rows); x (S rows)] then SiLU; the state becomes the last
// K-1 rows of that window. One thread per channel, looping over the chunk.
kernel void gdn_conv(device const float *x [[buffer(0)]], device float *state [[buffer(1)]],
                     device const float *w [[buffer(2)]], device float *out [[buffer(3)]],
                     constant uint3 &a [[buffer(4)]],  // C, K, S
                     uint c [[thread_position_in_grid]]) {
    const uint C = a.x, K = a.y, S = a.z, SL = K - 1;
    if (c >= C) return;
    for (uint t = 0; t < S; t++) {
        float acc = 0;
        for (uint k = 0; k < K; k++) {
            const uint i = t + k;  // window row
            acc += w[c * K + k] * (i < SL ? state[i * C + c] : x[(ulong)(i - SL) * C + c]);
        }
        out[(ulong)t * C + c] = silu(acc);
    }
    float keep[8];
    for (uint k = 0; k < SL; k++) {
        const uint i = S + k;
        keep[k] = i < SL ? state[i * C + c] : x[(ulong)(i - SL) * C + c];
    }
    for (uint k = 0; k < SL; k++) state[k * C + c] = keep[k];
}

// q, k heads: rms_norm with eps * inv^2, q scaled by inv^2, k by inv (inv = dk^-0.5).
// Grid (2 nk, S): x < nk are q heads, the rest k heads, of token y's row (stride cd).
kernel void gdn_qk_norm(device float *qk [[buffer(0)]], constant uint3 &a [[buffer(1)]],  // nk, dk, cd
                        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    const uint dk = a.y;
    device float *x = qk + (ulong)g.y * a.z + (ulong)g.x * dk;
    const float inv = rsqrt(float(dk)), eps = 1e-6f * inv * inv;
    float ss = 0;
    for (uint j = tid; j < dk; j += 256) ss += x[j] * x[j];
    ss = tg_sum256(ss, tmp, lane, sg);
    const float r = rsqrt(ss / dk + eps) * (g.x < a.x ? inv * inv : inv);
    for (uint j = tid; j < dk; j += 256) x[j] *= r;
}

// g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b), per value head and token.
kernel void gdn_gates(device const float *av [[buffer(0)]], device const float *bv [[buffer(1)]],
                      device const float *A_log [[buffer(2)]], device const float *dt_bias [[buffer(3)]],
                      device float *g [[buffer(4)]], device float *beta [[buffer(5)]], constant uint &nv [[buffer(6)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.x, i = gid.y * nv + gid.x;
    if (h >= nv) return;
    const float z = av[i] + dt_bias[h];
    const float sp = z > 20.0f ? z : log(1.0f + exp(z));
    g[i] = exp(-exp(A_log[h]) * sp);
    beta[i] = sigm(bv[i]);
}

// The delta-rule recurrence over the chunk. State [nv][dv][dk] with dk = 128: four lanes share a
// value row, each holding 32 state entries in registers. Grid (nv, dv / 32), 128 threads.
// qkv rows (stride cd): [q (nk*dk) | k (nk*dk) | v (nv*dv)], already normalised.
kernel void gdn_scan(device float *state [[buffer(0)]], device const float *qkv [[buffer(1)]],
                     device const float *g [[buffer(2)]], device const float *beta [[buffer(3)]],
                     device float *out [[buffer(4)]], constant uint4 &a [[buffer(5)]],  // nk, nv, dv, S
                     constant uint &cd [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint nk = a.x, nv = a.y, dv = a.z, S = a.w, dk = 128;
    const uint h = tg.x, vi = tg.y * 32 + tid / 4, qt = tid % 4, kh = h / (nv / nk);
    device float *row = state + ((ulong)h * dv + vi) * dk + qt * 32;
    float st[32];
    for (uint i = 0; i < 32; i++) st[i] = row[i];
    for (uint t = 0; t < S; t++) {
        device const float *base = qkv + (ulong)t * cd;
        device const float *q = base + kh * dk + qt * 32, *k = base + nk * dk + kh * dk + qt * 32;
        const float v = base[2 * nk * dk + h * dv + vi];
        const float gh = g[t * nv + h];
        float mem = 0;
        for (uint i = 0; i < 32; i++) {
            st[i] *= gh;
            mem += st[i] * k[i];
        }
        mem += simd_shuffle_xor(mem, 1);
        mem += simd_shuffle_xor(mem, 2);
        const float delta = (v - mem) * beta[t * nv + h];
        float o = 0;
        for (uint i = 0; i < 32; i++) {
            st[i] += k[i] * delta;
            o += st[i] * q[i];
        }
        o += simd_shuffle_xor(o, 1);
        o += simd_shuffle_xor(o, 2);
        if (qt == 0) out[(ulong)t * nv * dv + h * dv + vi] = o;
    }
    for (uint i = 0; i < 32; i++) row[i] = st[i];
}

// y_h = rms_norm(y_h, w) * act(z_h), act = sigmoid (Qwen4) or silu. Grid (nv, S), rows of nv * dv.
kernel void gdn_out_norm(device float *y [[buffer(0)]], device const float *z [[buffer(1)]],
                         device const float *w [[buffer(2)]], constant uint3 &a [[buffer(3)]],  // dv, sigmoid, nv
                         constant float &eps [[buffer(4)]],
                         uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    const uint dv = a.x;
    const ulong o = (ulong)g.y * a.z * dv + (ulong)g.x * dv;
    device float *x = y + o;
    device const float *zz = z + o;
    float ss = 0;
    for (uint j = tid; j < dv; j += 256) ss += x[j] * x[j];
    ss = tg_sum256(ss, tmp, lane, sg);
    const float r = rsqrt(ss / dv + eps);
    for (uint j = tid; j < dv; j += 256) x[j] = x[j] * r * w[j] * (a.y ? sigm(zz[j]) : silu(zz[j]));
}

// ---------------------------------------------------------------------------------------------
// QSA attention

// cs: RoPE table [position][rd], cos of the rd/2 frequencies then their sin (computed on the CPU in double).
// Per-head RMSNorm then rotate-half RoPE on the first rd dims, at position pos0 + t.
// Grid (heads, S): in + t*in_tok + h*in_stride -> out + t*out_tok + h*out_stride.
struct RopeArgs {
    uint D, in_stride, out_stride, rd;
    uint in_tok, out_tok, pos0, _pad;
    float eps;
};

template <typename TO>
kernel void norm_rope_heads_t(device const float *in [[buffer(0)]], device const float *w [[buffer(1)]],
                            device TO *out [[buffer(2)]], constant RopeArgs &a [[buffer(3)]],
                            device const float *cs [[buffer(4)]],
                            uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    threadgroup float nrm[512];
    device const float *x = in + (ulong)g.y * a.in_tok + (ulong)g.x * a.in_stride;
    float ss = 0;
    for (uint j = tid; j < a.D; j += 256) ss += x[j] * x[j];
    ss = tg_sum256(ss, tmp, lane, sg);
    const float r = rsqrt(ss / a.D + a.eps);
    for (uint j = tid; j < a.D; j += 256) nrm[j] = x[j] * r * w[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device TO *o = out + (ulong)g.y * a.out_tok + (ulong)g.x * a.out_stride;
    const uint half_rd = a.rd / 2;
    device const float *t = cs + (ulong)(a.pos0 + g.y) * a.rd;
    for (uint j = tid; j < a.D; j += 256) {
        if (j < a.rd) {
            const uint i = j < half_rd ? j : j - half_rd;
            const float c = t[i], s = t[half_rd + i];
            const float x1 = nrm[i], x2 = nrm[i + half_rd];
            o[j] = TO(j < half_rd ? x1 * c - x2 * s : x1 * s + x2 * c);
        } else {
            o[j] = TO(nrm[j]);
        }
    }
}
// float: queries, index keys and float32 K caches; half: float16 K caches.
template [[host_name("norm_rope_heads")]] kernel void norm_rope_heads_t<float>(
    device const float *, device const float *, device float *, constant RopeArgs &, device const float *, uint2, uint, uint, uint);
template [[host_name("norm_rope_heads_h")]] kernel void norm_rope_heads_t<half>(
    device const float *, device const float *, device half *, constant RopeArgs &, device const float *, uint2, uint, uint, uint);

// Block n0 + x completes: key = RoPE(k_layernorm(mean of its R raw keys)) at position n * R.
// Uses D, in_stride = R, out_stride = n0, rd, eps of RopeArgs.
kernel void qsa_block_key(device const float *raw [[buffer(0)]], device const float *w [[buffer(1)]],
                          device float *bk [[buffer(2)]], constant RopeArgs &a [[buffer(3)]],
                          device const float *cs [[buffer(4)]],
                          uint tgx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    threadgroup float mean[512];
    const uint D = a.D, R = a.in_stride, n = a.out_stride + tgx;
    for (uint j = tid; j < D; j += 256) {
        float s = 0;
        for (uint r = 0; r < R; r++) s += raw[(ulong)(n * R + r) * D + j];
        mean[j] = s / float(R);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (uint j = tid; j < D; j += 256) ss += mean[j] * mean[j];
    ss = tg_sum256(ss, tmp, lane, sg);
    const float r = rsqrt(ss / D + a.eps);
    for (uint j = tid; j < D; j += 256) mean[j] = mean[j] * r * w[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *o = bk + (ulong)n * D;
    const uint half_rd = a.rd / 2;
    device const float *t = cs + (ulong)(n * R) * a.rd;
    for (uint j = tid; j < D; j += 256) {
        if (j < a.rd) {
            const uint i = j < half_rd ? j : j - half_rd;
            const float c = t[i], s = t[half_rd + i];
            o[j] = j < half_rd ? mean[i] * c - mean[i + half_rd] * s : mean[i] * s + mean[i + half_rd] * c;
        } else {
            o[j] = mean[j];
        }
    }
}

// Query t (position pos0 + t) sees nc = (pos0 + t + 1) / R complete blocks.
struct QsaArgs {
    uint H, KV, D, R;
    uint KB, pos0, IH, ID;
    uint sc_stride;
    float scale;
};

// score[t][n] = sum over indexer heads of relu(iq_h . bk[n]) / sqrt(ID), n < nc. Threads (max nc, S).
kernel void qsa_scores(device const float *iq [[buffer(0)]], device const float *bk [[buffer(1)]],
                       device float *score [[buffer(2)]], constant QsaArgs &a [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, t = gid.y, nc = (a.pos0 + t + 1) / a.R;
    if (n >= nc) return;
    const uint H = a.IH, D = a.ID;
    device const float4 *k = (device const float4 *)(bk + (ulong)n * D);
    float s = 0;
    for (uint h = 0; h < H; h++) {
        device const float4 *q = (device const float4 *)(iq + ((ulong)t * H + h) * D);
        float d = 0;
        for (uint i = 0; i < D / 4; i++) d += dot(q[i], k[i]);
        s += max(d, 0.0f);
    }
    score[(ulong)t * a.sc_stride + n] = s * (1.0f / sqrt(float(D)));
}

// Top-KB blocks per query with nc > KB: bitonic sort by (score desc, index asc) in threadgroup memory,
// then the KB winners sorted by index ascending into sel[t]. Grid (1, S), 1024 threads.
// nc <= 4096: one sort of all scores. Beyond that (contexts over 16K tokens), a tournament: keep the KB
// best, refill the other 4096 - KB places with the next scores, sort again. The KB best of a union are
// the KB best of (the KB best so far + the new scores), so the result is exactly the same selection.
inline bool before(float sa, int ia, float sb, int ib) { return sa > sb || (sa == sb && ia < ib); }

inline void qsa_bitonic(threadgroup float *ks, threadgroup int *ki, uint N, uint tid) {
    for (uint size = 2; size <= N; size <<= 1)
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint i = tid; i < N; i += 1024) {
                const uint j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;  // "ascending" in the before() order
                    const bool sw = asc ? before(ks[j], ki[j], ks[i], ki[i]) : before(ks[i], ki[i], ks[j], ki[j]);
                    if (sw) {
                        float x = ks[i]; ks[i] = ks[j]; ks[j] = x;
                        int u = ki[i]; ki[i] = ki[j]; ki[j] = u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
}

kernel void qsa_topk(device const float *score [[buffer(0)]], device int *sel [[buffer(1)]],
                     constant QsaArgs &a [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ks[4096];
    threadgroup int ki[4096];
    const uint t = tg.y, nc = (a.pos0 + t + 1) / a.R, K = a.KB;
    if (nc <= K) return;
    device const float *sc = score + (ulong)t * a.sc_stride;
    uint N = 1;
    while (N < nc && N < 4096) N <<= 1;
    for (uint i = tid; i < N; i += 1024) {
        ks[i] = i < nc ? sc[i] : -INFINITY;
        ki[i] = i < nc ? int(i) : 0x7fffffff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_bitonic(ks, ki, N, tid);
    for (uint next = 4096; next < nc; next += 4096 - K) {  // only when nc > 4096 (then N = 4096)
        for (uint i = K + tid; i < 4096; i += 1024) {
            const uint n = next + i - K;
            ks[i] = n < nc ? sc[n] : -INFINITY;
            ki[i] = n < nc ? int(n) : 0x7fffffff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_bitonic(ks, ki, 4096, tid);
    }
    for (uint size = 2; size <= K; size <<= 1)  // K is a power of two
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint i = tid; i < K; i += 1024) {
                const uint j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    if (asc ? ki[i] > ki[j] : ki[i] < ki[j]) {
                        int u = ki[i]; ki[i] = ki[j]; ki[j] = u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    for (uint i = tid; i < K; i += 1024) sel[(ulong)t * K + i] = ki[i];
}

// Attention for query t over: if nc > KB, blocks sel[t][0..KB) * R + r then nc*R .. pos; else 0..pos.
// Grid (H, S), 256 threads. np <= KB*R + R - 1.
#define QSA_MAX_NP 2304

// KT, KT4: the K / V cache's element and 4-vector types (float or half); arithmetic stays float.
template <typename KT, typename KT4>
kernel void qsa_attn_t(device const float *q [[buffer(0)]], device const KT *kc [[buffer(1)]],
                     device const KT *vc [[buffer(2)]], device const int *sel [[buffer(3)]],
                     device const float *qraw [[buffer(4)]], device float *out [[buffer(5)]],
                     constant QsaArgs &a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[QSA_MAX_NP];
    threadgroup int ps[QSA_MAX_NP];
    threadgroup float tmp[8];
    const uint h = tg.x, t = tg.y, D = a.D, KVD = a.KV * D, g = h / (a.H / a.KV);
    const uint pos = a.pos0 + t, nc = (pos + 1) / a.R, nsel = nc > a.KB ? a.KB : 0, nblk = nsel * a.R;
    const uint np = nsel ? nblk + (pos + 1 - nc * a.R) : pos + 1;
    device const int *st = sel + (ulong)t * a.KB;
    for (uint i = tid; i < np; i += 256) ps[i] = nsel ? (i < nblk ? st[i / a.R] * a.R + i % a.R : nc * a.R + (i - nblk)) : i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float4 *qv = (device const float4 *)(q + ((ulong)t * a.H + h) * D);
    float mx = -INFINITY;
    for (uint i = tid; i < np; i += 256) {
        device const KT4 *kv = (device const KT4 *)(kc + (ulong)ps[i] * KVD + g * D);
        float d = 0;
        for (uint j = 0; j < D / 4; j++) d += dot(qv[j], float4(kv[j]));
        sc[i] = d * a.scale;
        mx = max(mx, sc[i]);
    }
    mx = simd_max(mx);
    if (lane == 0) tmp[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = tmp[0];
    for (uint i = 1; i < 8; i++) mx = max(mx, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0;
    for (uint i = tid; i < np; i += 256) {
        sc[i] = exp(sc[i] - mx);
        den += sc[i];
    }
    den = tg_sum256(den, tmp, lane, sg);
    device const float *gate = qraw + ((ulong)t * a.H + h) * 2 * D + D;  // q_proj rows: [h][q (D) | gate (D)]
    for (uint j = tid; j < D; j += 256) {
        float o = 0;
        for (uint i = 0; i < np; i++) o += sc[i] * float(vc[(ulong)ps[i] * KVD + g * D + j]);
        out[((ulong)t * a.H + h) * D + j] = (o / den) * sigm(gate[j]);
    }
}

template [[host_name("qsa_attn")]] kernel void qsa_attn_t<float, float4>(
    device const float *, device const float *, device const float *, device const int *, device const float *, device float *,
    constant QsaArgs &, uint2, uint, uint, uint);
template [[host_name("qsa_attn_h")]] kernel void qsa_attn_t<half, half4>(
    device const float *, device const half *, device const half *, device const int *, device const float *, device float *,
    constant QsaArgs &, uint2, uint, uint, uint);

// The same attention for the 8 query heads that share one KV head, in one threadgroup: each selected
// key and value row is read from memory once for all 8 heads (qsa_attn reads it once per head).
// Pass 1 finds each head's maximum score, pass 2 recomputes the scores tile by tile (256 keys), takes
// exp(score - max) and accumulates the values. Per head, every sum is formed in the same order as in
// qsa_attn, so the results are bitwise identical. Needs D = 256 and H / KV = 8. Grid (KV, S), 256 threads.
// KT, KT4: the K / V cache's element and 4-vector types (float or half); arithmetic stays float.
template <typename KT, typename KT4>
kernel void qsa_attn_g_t(device const float *q [[buffer(0)]], device const KT *kc [[buffer(1)]],
                       device const KT *vc [[buffer(2)]], device const int *sel [[buffer(3)]],
                       device const float *qraw [[buffer(4)]], device float *out [[buffer(5)]],
                       constant QsaArgs &a [[buffer(6)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HG = 8, DD = 256, TILE = 256;
    threadgroup int ps[QSA_MAX_NP];
    threadgroup float4 qs[HG * DD / 4];
    threadgroup float sc[HG * TILE];
    threadgroup float tmp[8 * HG];
    const uint g = tg.x, t = tg.y, KVD = a.KV * DD;
    const uint pos = a.pos0 + t, nc = (pos + 1) / a.R, nsel = nc > a.KB ? a.KB : 0, nblk = nsel * a.R;
    const uint np = nsel ? nblk + (pos + 1 - nc * a.R) : pos + 1;
    device const int *st = sel + (ulong)t * a.KB;
    for (uint i = tid; i < np; i += 256) ps[i] = nsel ? (i < nblk ? st[i / a.R] * a.R + i % a.R : nc * a.R + (i - nblk)) : i;
    device const float4 *qg = (device const float4 *)(q + ((ulong)t * a.H + g * HG) * DD);
    for (uint i = tid; i < HG * DD / 4; i += 256) qs[i] = qg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx[HG];
    for (uint h = 0; h < HG; h++) mx[h] = -INFINITY;
    for (uint i = tid; i < np; i += 256) {
        device const KT4 *kv = (device const KT4 *)(kc + (ulong)ps[i] * KVD + g * DD);
        float d[HG] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = 0; j < DD / 4; j++) {
            const float4 k4 = float4(kv[j]);
            for (uint h = 0; h < HG; h++) d[h] += dot(qs[h * (DD / 4) + j], k4);
        }
        for (uint h = 0; h < HG; h++) mx[h] = max(mx[h], d[h] * a.scale);
    }
    for (uint h = 0; h < HG; h++) {
        const float m = simd_max(mx[h]);
        if (lane == 0) tmp[h * 8 + sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < HG; h++) {
        float m = tmp[h * 8];
        for (uint i = 1; i < 8; i++) m = max(m, tmp[h * 8 + i]);
        mx[h] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den[HG] = {0, 0, 0, 0, 0, 0, 0, 0}, o[HG] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint j = tid;  // this thread's output dimension (DD = 256 threads)
    for (uint b0 = 0; b0 < np; b0 += TILE) {
        const uint i = b0 + tid;
        if (i < np) {
            device const KT4 *kv = (device const KT4 *)(kc + (ulong)ps[i] * KVD + g * DD);
            float d[HG] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint jj = 0; jj < DD / 4; jj++) {
                const float4 k4 = float4(kv[jj]);
                for (uint h = 0; h < HG; h++) d[h] += dot(qs[h * (DD / 4) + jj], k4);
            }
            for (uint h = 0; h < HG; h++) {
                const float e = exp(d[h] * a.scale - mx[h]);
                sc[h * TILE + tid] = e;
                den[h] += e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n = min(TILE, np - b0);
        for (uint k = 0; k < n; k++) {
            const float v = float(vc[(ulong)ps[b0 + k] * KVD + g * DD + j]);
            for (uint h = 0; h < HG; h++) o[h] += sc[h * TILE + k] * v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint h = 0; h < HG; h++) {
        const float sden = simd_sum(den[h]);
        if (lane == 0) tmp[h * 8 + sg] = sden;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < HG; h++) {
        float r = 0;
        for (uint i = 0; i < 8; i++) r += tmp[h * 8 + i];
        const uint hh = g * HG + h;
        device const float *gate = qraw + ((ulong)t * a.H + hh) * 2 * DD + DD;
        out[((ulong)t * a.H + hh) * DD + j] = (o[h] / r) * sigm(gate[j]);
    }
}

template [[host_name("qsa_attn_g")]] kernel void qsa_attn_g_t<float, float4>(
    device const float *, device const float *, device const float *, device const int *, device const float *, device float *,
    constant QsaArgs &, uint2, uint, uint, uint);
template [[host_name("qsa_attn_g_h")]] kernel void qsa_attn_g_t<half, half4>(
    device const float *, device const half *, device const half *, device const int *, device const float *, device float *,
    constant QsaArgs &, uint2, uint, uint, uint);

// Decode-sized chunks (split-K, as in flash-decoding): the selected keys of one (KV head, token) are
// cut into QSA_PARTS contiguous parts, one threadgroup each, so a single token still occupies
// KV x QSA_PARTS threadgroups while every K / V row is read once for all 8 query heads. Each part
// writes, per head, its maximum score m, sum l = sum exp(s - m) and o = sum exp(s - m) v into
// part[((t * KV + g) * QSA_PARTS + p) * 8 + h][DD + 2] (o, then m, l); qsa_attn_merge combines them.
// Needs D = 256 and H / KV = 8. Grid (KV, S, QSA_PARTS), 256 threads.
#define QSA_PARTS 8
#define QSA_PART_MAX (QSA_MAX_NP / QSA_PARTS + 8)
// KT, KT4: the K / V cache's element and 4-vector types (float or half); arithmetic stays float.
template <typename KT, typename KT4>
kernel void qsa_attn_part_t(device const float *q [[buffer(0)]], device const KT *kc [[buffer(1)]],
                          device const KT *vc [[buffer(2)]], device const int *sel [[buffer(3)]],
                          device float *part [[buffer(4)]], constant QsaArgs &a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HG = 8, DD = 256, NPP = QSA_PART_MAX;
    threadgroup int ps[NPP];
    threadgroup float4 qs[HG * DD / 4];
    threadgroup float sc[HG * NPP];
    threadgroup float tmp[8 * HG];
    const uint g = tg.x, t = tg.y, p = tg.z, KVD = a.KV * DD;
    const uint pos = a.pos0 + t, nc = (pos + 1) / a.R, nsel = nc > a.KB ? a.KB : 0, nblk = nsel * a.R;
    const uint np = nsel ? nblk + (pos + 1 - nc * a.R) : pos + 1;
    const uint per = (np + QSA_PARTS - 1) / QSA_PARTS, lo = min(np, p * per), n = min(np, lo + per) - lo;
    device const int *st = sel + (ulong)t * a.KB;
    for (uint i = tid; i < n; i += 256) {
        const uint k = lo + i;
        ps[i] = nsel ? (k < nblk ? st[k / a.R] * a.R + k % a.R : nc * a.R + (k - nblk)) : k;
    }
    device const float4 *qg = (device const float4 *)(q + ((ulong)t * a.H + g * HG) * DD);
    for (uint i = tid; i < HG * DD / 4; i += 256) qs[i] = qg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx[HG];
    for (uint h = 0; h < HG; h++) mx[h] = -INFINITY;
    for (uint i = tid; i < n; i += 256) {
        device const KT4 *kv = (device const KT4 *)(kc + (ulong)ps[i] * KVD + g * DD);
        float d[HG] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = 0; j < DD / 4; j++) {
            const float4 k4 = float4(kv[j]);
            for (uint h = 0; h < HG; h++) d[h] += dot(qs[h * (DD / 4) + j], k4);
        }
        for (uint h = 0; h < HG; h++) {
            sc[h * NPP + i] = d[h] * a.scale;
            mx[h] = max(mx[h], sc[h * NPP + i]);
        }
    }
    for (uint h = 0; h < HG; h++) {
        const float m = simd_max(mx[h]);
        if (lane == 0) tmp[h * 8 + sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < HG; h++) {
        float m = tmp[h * 8];
        for (uint i = 1; i < 8; i++) m = max(m, tmp[h * 8 + i]);
        mx[h] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den[HG] = {0, 0, 0, 0, 0, 0, 0, 0}, o[HG] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = tid; i < n; i += 256)
        for (uint h = 0; h < HG; h++) {
            const float e = exp(sc[h * NPP + i] - mx[h]);
            sc[h * NPP + i] = e;
            den[h] += e;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = tid;
    for (uint k = 0; k < n; k++) {
        const float v = float(vc[(ulong)ps[k] * KVD + g * DD + j]);
        for (uint h = 0; h < HG; h++) o[h] += sc[h * NPP + k] * v;
    }
    for (uint h = 0; h < HG; h++) {
        const float sden = simd_sum(den[h]);
        if (lane == 0) tmp[h * 8 + sg] = sden;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *pb = part + ((ulong)(t * a.KV + g) * QSA_PARTS + p) * HG * (DD + 2);
    for (uint h = 0; h < HG; h++) {
        pb[h * (DD + 2) + j] = o[h];
        if (tid == 0) {
            float r = 0;
            for (uint i = 0; i < 8; i++) r += tmp[h * 8 + i];
            pb[h * (DD + 2) + DD] = mx[h], pb[h * (DD + 2) + DD + 1] = r;
        }
    }
}

template [[host_name("qsa_attn_part")]] kernel void qsa_attn_part_t<float, float4>(
    device const float *, device const float *, device const float *, device const int *, device float *, constant QsaArgs &,
    uint3, uint, uint, uint);
template [[host_name("qsa_attn_part_h")]] kernel void qsa_attn_part_t<half, half4>(
    device const float *, device const half *, device const half *, device const int *, device float *, constant QsaArgs &,
    uint3, uint, uint, uint);

// Combines the parts: out = (sum_p o_p exp(m_p - M)) / (sum_p l_p exp(m_p - M)) * sigmoid(gate),
// M = max_p m_p (empty parts have m = -inf, l = 0). Grid (H, S), 256 threads.
kernel void qsa_attn_merge(device const float *part [[buffer(0)]], device const float *qraw [[buffer(1)]],
                           device float *out [[buffer(2)]], constant QsaArgs &a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HG = 8, DD = 256;
    const uint h = tg.x, t = tg.y, g = h / HG, hh = h % HG, j = tid;
    device const float *pb = part + (ulong)(t * a.KV + g) * QSA_PARTS * HG * (DD + 2) + hh * (DD + 2);
    float M = -INFINITY;
    for (uint p = 0; p < QSA_PARTS; p++) M = max(M, pb[p * HG * (DD + 2) + DD]);
    float L = 0, O = 0;
    for (uint p = 0; p < QSA_PARTS; p++) {
        device const float *x = pb + p * HG * (DD + 2);
        if (x[DD] == -INFINITY) continue;
        const float w = exp(x[DD] - M);
        L += x[DD + 1] * w;
        O += x[j] * w;
    }
    device const float *gate = qraw + ((ulong)t * a.H + h) * 2 * DD + DD;
    out[((ulong)t * a.H + h) * DD + j] = (O / L) * sigm(gate[j]);
}

// ---------------------------------------------------------------------------------------------
// MoE

// act[i] = silu(gate[i]) * up[i]
kernel void swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                   device float *act [[buffer(2)]], constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) act[i] = silu(gate[i]) * up[i];
}

// y[t][j] = sum_k w[t][k] * eo[t*K + k][j] + sigmoid(sgate[t]) * sh[t][j]. Threads (D, S).
kernel void moe_combine(device const float *eo [[buffer(0)]], device const float *w [[buffer(1)]],
                        device const float *sh [[buffer(2)]], device const float *sgate [[buffer(3)]],
                        device float *y [[buffer(4)]], constant uint2 &a [[buffer(5)]],  // D, K
                        uint2 gid [[thread_position_in_grid]]) {
    const uint D = a.x, K = a.y, j = gid.x, t = gid.y;
    if (j >= D) return;
    float acc = 0;
    for (uint k = 0; k < K; k++) acc += eo[(ulong)(t * K + k) * D + j] * w[t * K + k];
    y[(ulong)t * D + j] = acc + sigm(sgate[t]) * sh[(ulong)t * D + j];
}

// ---------------------------------------------------------------------------------------------
// Engram: per stream s, gate = sign-sqrt(rms(key_s) . rms(h_s) / sqrt(D)), gated_s = sigmoid(gate) * value;
// normc_s = rms(gated_s) * norm_conv_s. Grid (hc, S); key/h/gated/normc rows of hc*D, value rows of D.
kernel void ple_gate(device const float *key [[buffer(0)]], device const float *h [[buffer(1)]],
                     device const float *val [[buffer(2)]], device const float *nk [[buffer(3)]],
                     device const float *nq [[buffer(4)]], device const float *ncw [[buffer(5)]],
                     device float *gated [[buffer(6)]], device float *normc [[buffer(7)]],
                     constant uint2 &a [[buffer(8)]], constant float &eps [[buffer(9)]],  // D, hc
                     uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    const uint D = a.x, s = g.x, t = g.y;
    const ulong o = (ulong)t * a.y * D + (ulong)s * D;
    device const float *k = key + o, *x = h + o, *v = val + (ulong)t * D;
    float sk = 0, sq = 0;
    for (uint j = tid; j < D; j += 256) sk += k[j] * k[j], sq += x[j] * x[j];
    sk = tg_sum256(sk, tmp, lane, sg);
    sq = tg_sum256(sq, tmp, lane, sg);
    const float rk = rsqrt(sk / D + eps), rq = rsqrt(sq / D + eps);
    float d = 0;
    for (uint j = tid; j < D; j += 256) d += (k[j] * rk * nk[s * D + j]) * (x[j] * rq * nq[s * D + j]);
    d = tg_sum256(d, tmp, lane, sg) * (1.0f / sqrt(float(D)));
    const float gv = sqrt(max(fabs(d), 1e-6f)) * sign(d), sgm = sigm(gv);
    float sc = 0;
    for (uint j = tid; j < D; j += 256) {
        const float y = sgm * v[j];
        gated[o + j] = y;
        sc += y * y;
    }
    sc = tg_sum256(sc, tmp, lane, sg);
    const float rc = rsqrt(sc / D + eps);
    for (uint j = tid; j < D; j += 256) normc[o + j] = gated[o + j] * rc * ncw[s * D + j];
}

// Dilated depthwise conv (kernel K, dilation dil) over [state (SL = (K-1) dil rows); normc (S rows)],
// then out = gated + silu(conv), h += out; the state becomes the window's last SL rows.
// One thread per channel (C = hc * D), looping over the chunk.
kernel void ple_conv(device const float *normc [[buffer(0)]], device const float *gated [[buffer(1)]],
                     device float *state [[buffer(2)]], device const float *w [[buffer(3)]],
                     device float *h [[buffer(4)]], device float *ple_out [[buffer(5)]],
                     constant uint4 &a [[buffer(6)]],  // C, K, dil, S
                     uint c [[thread_position_in_grid]]) {
    const uint C = a.x, K = a.y, dil = a.z, S = a.w, SL = (K - 1) * dil;
    if (c >= C) return;
    for (uint t = 0; t < S; t++) {
        float acc = 0;
        for (uint k = 0; k < K; k++) {
            const uint i = t + k * dil;  // window row
            acc += w[c * K + k] * (i < SL ? state[(ulong)i * C + c] : normc[(ulong)(i - SL) * C + c]);
        }
        const float o = gated[(ulong)t * C + c] + silu(acc);
        ple_out[(ulong)t * C + c] = o;
        h[(ulong)t * C + c] += o;
    }
    float keep[16];
    for (uint k = 0; k < SL; k++) {
        const uint i = S + k;
        keep[k] = i < SL ? state[(ulong)i * C + c] : normc[(ulong)(i - SL) * C + c];
    }
    for (uint k = 0; k < SL; k++) state[(ulong)k * C + c] = keep[k];
}
