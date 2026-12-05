// mm_tensor_bench.h: does a Metal 4 tensor-op GEMM (MetalPerformancePrimitives matmul2d) beat the engine's
// float32 simdgroup-matrix GEMM (mm_g in qwen4_kernels.metal) on prefill-shaped products?
// On GPUs with matrix units (A19 / M5 and later) matmul2d is how those units are reached; elsewhere it
// runs on the shader cores. Variants, all with the engine's dequantisation (w = q * s + b, group 64)
// into threadgroup memory and float32 accumulation:
//   mm_g      the engine's kernel (baseline)
//   tx_f32    matmul2d, float x float -> float
//   tx_f32r   the same with relaxed_precision (the implementation may trade accuracy for speed)
//   tx_f16    matmul2d, half x half -> float (weights and activations rounded to half in the tile)
// Each is checked against a double-precision CPU product on sampled outputs.
// Header-only: used by tools/mm_tensor_bench.m (Mac) and by the app (launch argument -benchMatmul YES).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *q4b_tensor_src =
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace mpp::tensor_ops;\n"
    "// Dense mode only. Output tile: TT tokens x 64 rows; k in steps of 32.\n"
    "template <int BITS, typename T, bool RELAXED>\n"
    "kernel void mm_tx(device const uchar *W [[buffer(0)]], device const ushort *S [[buffer(1)]],\n"
    "                  device const ushort *B [[buffer(2)]], device const float *X [[buffer(3)]],\n"
    "                  device float *Y [[buffer(4)]], constant MMArgs &a [[buffer(5)]],\n"
    "                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    "    constexpr int R = 64, TT = 64, KS = 32;\n"
    "    threadgroup T wt[R * KS];   // weights [r][k]\n"
    "    threadgroup T xs[TT * KS];  // X [t][k]\n"
    "    const uint row0 = tg.x * R, t0 = tg.y * TT;\n"
    "    const uint ng = a.in_dim / 64;\n"
    "    const uint wr = tid >> 1, wk = (tid & 1) * 16, grow = row0 + wr;\n"
    "    const bool wvalid = grow < a.out_dim;\n"
    "    device const uchar *w = W + (ulong)(wvalid ? grow : 0) * (a.in_dim * BITS / 8);\n"
    "    device const ushort *s = S + (ulong)(wvalid ? grow : 0) * ng;\n"
    "    device const ushort *b = B + (ulong)(wvalid ? grow : 0) * ng;\n"
    "    const uint xt = tid >> 1, xk = (tid & 1) * 16;\n"
    "    const uint xrow = min(t0 + xt, a.n_tok - 1);\n"
    "    device const float *xp = X + (ulong)xrow * a.x_stride;\n"
    "    constexpr auto desc = matmul2d_descriptor(TT, R, KS, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto tA = tensor<threadgroup T, extents<int32_t, KS, TT>, tensor_inline>(xs, extents<int32_t, KS, TT>());\n"
    "    auto tB = tensor<threadgroup T, extents<int32_t, KS, R>, tensor_inline>(wt, extents<int32_t, KS, R>());\n"
    "    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
    "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;\n"
    "    for (uint k0 = 0; k0 < a.in_dim; k0 += KS) {\n"
    "        const float sc = wvalid ? bf16f(s[k0 / 64]) : 0.0f, bi = wvalid ? bf16f(b[k0 / 64]) : 0.0f;\n"
    "        for (uint uu = 0; uu < 2; uu++) {\n"
    "            const uint u = (k0 + wk) / 8 + uu;\n"
    "            float q[8];\n"
    "            if (BITS == 5) unpack8_5(w, u * 5, q);\n"
    "            else unpack8<BITS>(w + u * BITS, q);\n"
    "            for (int j = 0; j < 8; j++) wt[wr * KS + wk + uu * 8 + j] = T(q[j] * sc + bi);\n"
    "        }\n"
    "        for (uint j = 0; j < 16; j += 4) {\n"
    "            const float4 v = *(device const float4 *)(xp + k0 + xk + j);\n"
    "            xs[xt * KS + xk + j] = T(v.x), xs[xt * KS + xk + j + 1] = T(v.y);\n"
    "            xs[xt * KS + xk + j + 2] = T(v.z), xs[xt * KS + xk + j + 3] = T(v.w);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        op.run(tA, tB, cT);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    auto Yt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(a.out_dim, a.n_tok),\n"
    "                                                                 array<int32_t, 2>({1, (int32_t)a.y_stride}));\n"
    "    cT.store(Yt.slice(row0, t0));\n"
    "}\n"
    "#define TX_INST(BITS, T, R, NAME) template [[host_name(NAME)]] kernel void mm_tx<BITS, T, R>(\\\n"
    "    device const uchar *, device const ushort *, device const ushort *, device const float *, device float *,\\\n"
    "    constant MMArgs &, uint3, uint);\n"
    "TX_INST(4, float, false, \"tx4_f32\") TX_INST(4, float, true, \"tx4_f32r\") TX_INST(4, half, false, \"tx4_f16\")\n"
    "TX_INST(8, float, false, \"tx8_f32\") TX_INST(8, float, true, \"tx8_f32r\") TX_INST(8, half, false, \"tx8_f16\")\n";

typedef struct {
    uint32_t out_dim, in_dim, n_tok, x_stride, y_stride, w_stride, sb_stride, in_div, segmented;
} Q4BArgs;  // = MMArgs

static float q4b_bf16(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t q4b_tobf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

// Appends a report to out. Returns 0, or -1 if the tensor-op library does not build here.
static int q4b_bench_matmul(const char *kernels_path, char *out, size_t len) {
    @autoreleasepool {
        size_t used = 0;
#define Q4B_P(...) (used += (size_t)snprintf(out + used, used < len ? len - used : 0, __VA_ARGS__))
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        NSString *base = [NSString stringWithContentsOfFile:@(kernels_path) encoding:NSUTF8StringEncoding error:&err];
        if (!base) { Q4B_P("bench: cannot read %s\n", kernels_path); return -1; }
        NSString *src = [base stringByAppendingString:@(q4b_tensor_src)];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        if (@available(macOS 26.0, iOS 26.0, *)) opt.languageVersion = MTLLanguageVersion4_0;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { Q4B_P("bench: tensor-op library failed to build: %s\n", err.localizedDescription.UTF8String); return -1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        Q4B_P("bench: %s, matmul2d tensor ops vs the engine's simdgroup GEMM (mm_g)\n", dev.name.UTF8String);
        struct { int bits, out, in, ntok; const char *what; } shapes[] = {
            {8, 8192, 2048, 2048, "DeltaNet-like projection, 8-bit"},
            {4, 512, 2048, 2048, "expert gate/up shape, 4-bit"},
            {4, 2048, 512, 2048, "expert down shape (4-bit here)"},
        };
        for (int si = 0; si < 3; si++) {
            const int bits = shapes[si].bits, n_out = shapes[si].out, n_in = shapes[si].in, n_tok = shapes[si].ntok, ng = n_in / 64;
            const size_t wbytes = (size_t)n_out * n_in * bits / 8;
            id<MTLBuffer> Wb = [dev newBufferWithLength:wbytes + 16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Sb = [dev newBufferWithLength:(size_t)n_out * ng * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Bb = [dev newBufferWithLength:(size_t)n_out * ng * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Xb = [dev newBufferWithLength:(size_t)n_tok * n_in * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Yb = [dev newBufferWithLength:(size_t)n_tok * n_out * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            srand48(1234 + si);
            uint8_t *w = Wb.contents;
            for (size_t i = 0; i < wbytes + 16; i++) w[i] = (uint8_t)(lrand48() & 255);
            uint16_t *sc = Sb.contents, *bi = Bb.contents;
            const float qmax = (float)((1 << bits) - 1);
            for (int i = 0; i < n_out * ng; i++) {
                const float s = (float)(0.5 + drand48()) * 0.02f / qmax * 15.0f;
                sc[i] = q4b_tobf16(s), bi[i] = q4b_tobf16(-s * qmax * 0.5f * (float)(0.8 + 0.4 * drand48()));
            }
            float *x = Xb.contents;
            for (size_t i = 0; i < (size_t)n_tok * n_in; i++) x[i] = (float)((drand48() - 0.5) * 2.0 * (1.0 + 3.0 * (i % 97 == 0)));
            // CPU reference on sampled outputs
            enum { NS = 256 };
            int sr[NS], st[NS];
            double ref[NS], refmax = 0;
            for (int k = 0; k < NS; k++) {
                sr[k] = (int)(lrand48() % n_out), st[k] = (int)(lrand48() % n_tok);
                double acc = 0;
                const uint8_t *row = w + (size_t)sr[k] * n_in * bits / 8;
                for (int c = 0; c < n_in; c++) {
                    uint32_t qv;
                    if (bits == 8) qv = row[c];
                    else qv = (row[c / 2] >> (4 * (c & 1))) & 15;
                    const double wv = qv * (double)q4b_bf16(sc[sr[k] * ng + c / 64]) + (double)q4b_bf16(bi[sr[k] * ng + c / 64]);
                    acc += wv * x[(size_t)st[k] * n_in + c];
                }
                ref[k] = acc;
                if (fabs(acc) > refmax) refmax = fabs(acc);
            }
            Q4B_P("  %s: %d x %d, %d tokens (%.1f GFLOP)\n", shapes[si].what, n_out, n_in, n_tok, 2.0 * n_out * n_in * n_tok / 1e9);
            enum { NV = 6 };
            const char *names[NV] = {"mm_g t16", "mm_g t32", "mm_g t64", "tx_f32", "tx_f32r", "tx_f16"};
            const int tts[NV] = {16, 32, 64, 64, 64, 64};
            id<MTLComputePipelineState> pipes[NV] = {nil};
            for (int v = 0; v < NV; v++) {
                NSString *fn = v < 3 ? [NSString stringWithFormat:@"mm_g%d_t%d", bits, tts[v]]
                                     : [NSString stringWithFormat:@"tx%d_%s", bits, v == 3 ? "f32" : v == 4 ? "f32r" : "f16"];
                id<MTLFunction> f = [lib newFunctionWithName:fn];
                pipes[v] = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
                if (!pipes[v]) Q4B_P("    %-8s unavailable: %s\n", names[v], err ? err.localizedDescription.UTF8String : "no function");
            }
            Q4BArgs a = {(uint32_t)n_out, (uint32_t)n_in, (uint32_t)n_tok, (uint32_t)n_in, (uint32_t)n_out, 0, 0, 1, 0};
            // Timing: per round, each variant runs 6 times in back-to-back command buffers (the GPU never
            // idles, so its clock stays up); rounds alternate the variant order; best time over all.
            double best[NV], maxerr[NV];
            for (int v = 0; v < NV; v++) best[v] = 1e9, maxerr[v] = 0;
            for (int round = 0; round < 4; round++) {
                for (int vi = 0; vi < NV; vi++) {
                    const int v = round % 2 ? NV - 1 - vi : vi;
                    if (!pipes[v]) continue;
                    id<MTLCommandBuffer> cbs[6];
                    for (int rep = 0; rep < 6; rep++) {
                        cbs[rep] = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cbs[rep] computeCommandEncoder];
                        [e setComputePipelineState:pipes[v]];
                        [e setBuffer:Wb offset:0 atIndex:0], [e setBuffer:Sb offset:0 atIndex:1], [e setBuffer:Bb offset:0 atIndex:2];
                        [e setBuffer:Xb offset:0 atIndex:3], [e setBuffer:Yb offset:0 atIndex:4];
                        [e setBytes:&a length:sizeof a atIndex:5];
                        [e setBuffer:dummy offset:0 atIndex:6], [e setBuffer:dummy offset:0 atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake((n_out + 63) / 64, (n_tok + tts[v] - 1) / tts[v], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                        [cbs[rep] commit];
                    }
                    [cbs[5] waitUntilCompleted];
                    for (int rep = 1; rep < 6; rep++) {
                        if (cbs[rep].error) { Q4B_P("    %-8s GPU error: %s\n", names[v], cbs[rep].error.localizedDescription.UTF8String); pipes[v] = nil; break; }
                        const double t = cbs[rep].GPUEndTime - cbs[rep].GPUStartTime;
                        if (t < best[v]) best[v] = t;
                    }
                    const float *y = Yb.contents;
                    for (int k = 0; k < NS; k++) {
                        const double d = fabs((double)y[(size_t)st[k] * n_out + sr[k]] - ref[k]);
                        if (d > maxerr[v]) maxerr[v] = d;
                    }
                    memset(Yb.contents, 0, (size_t)n_tok * n_out * 4);  // each variant must write every output itself
                }
            }
            for (int v = 0; v < NV; v++)
                if (pipes[v])
                    Q4B_P("    %-8s %7.2f ms  %5.2f TFLOP/s  max |err| / max |y| = %.1e\n", names[v], 1e3 * best[v],
                          2.0 * n_out * n_in * n_tok / best[v] / 1e12, maxerr[v] / refmax);
        }
#undef Q4B_P
        return 0;
    }
}
