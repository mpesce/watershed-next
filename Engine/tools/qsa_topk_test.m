// qsa_topk_test: the GPU QSA block selection (qsa_topk in qwen4_kernels.metal) against a CPU sort, on random
// scores with many ties, for block counts below and above the 4,096 that fit one threadgroup sort.
//   clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/qsa_topk_test.m -o qsa_topk_test
//   ./qsa_topk_test qwen4_kernels.metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint32_t H, KV, D, R, KB, pos0, IH, ID, sc_stride;
    float scale;
} QsaArgs;  // = QsaArgs in qwen4_kernels.metal

typedef struct { float s; int i; } SI;
static int before_cmp(const void *x, const void *y) {
    const SI *a = x, *b = y;
    if (a->s != b->s) return a->s > b->s ? -1 : 1;
    return a->i - b->i;
}
static int int_cmp(const void *x, const void *y) { return *(const int *)x - *(const int *)y; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: qsa_topk_test qwen4_kernels.metal\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_topk"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const uint32_t R = 4, KB = 512;
        const int ncs[] = {513, 600, 4095, 4096, 4097, 5000, 7680, 8192, 8193, 12000, 16384, 16385, 24000, 32768};
        const int NT = sizeof ncs / sizeof *ncs;
        const uint32_t stride = 32768 + 1;
        int fails = 0;
        for (int trial = 0; trial < 4; trial++) {
            // one token per nc; token t has nc = (pos0 + t + 1) / R -> give each its own launch
            for (int k = 0; k < NT; k++) {
                const int nc = ncs[k];
                id<MTLBuffer> sb = [dev newBufferWithLength:stride * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> selb = [dev newBufferWithLength:KB * 4 options:MTLResourceStorageModeShared];
                float *sc = sb.contents;
                const int levels = trial == 0 ? 7 : trial == 1 ? 1000 : trial == 2 ? 1 : 1 << 30;  // ties galore .. none
                for (int i = 0; i < nc; i++) sc[i] = (float)(arc4random_uniform(levels)) * 0.25f;
                QsaArgs a = {16, 2, 256, R, KB, (uint32_t)(nc * R - 1), 4, 128, stride, 1};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p];
                [e setBuffer:sb offset:0 atIndex:0];
                [e setBuffer:selb offset:0 atIndex:1];
                [e setBytes:&a length:sizeof a atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                SI *all = malloc(nc * sizeof(SI));
                for (int i = 0; i < nc; i++) all[i] = (SI){sc[i], i};
                qsort(all, nc, sizeof(SI), before_cmp);
                int ref[KB];
                for (int i = 0; i < (int)KB; i++) ref[i] = all[i].i;
                qsort(ref, KB, sizeof(int), int_cmp);
                const int *got = selb.contents;
                int bad = 0;
                for (int i = 0; i < (int)KB; i++) bad += got[i] != ref[i];
                if (bad) fails++, printf("FAIL trial %d nc %d: %d of %d differ\n", trial, nc, bad, KB);
                free(all);
            }
        }
        printf("%s: %d cases x 4 score distributions\n", fails ? "FAILED" : "all identical to the CPU sort", NT);
        return fails != 0;
    }
}
