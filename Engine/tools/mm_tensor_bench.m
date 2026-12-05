// mm_tensor_bench: Mac driver for mm_tensor_bench.h.
//   clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/mm_tensor_bench.m -o mm_tensor_bench
//   ./mm_tensor_bench qwen4_kernels.metal
#include "mm_tensor_bench.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: mm_tensor_bench qwen4_kernels.metal\n"); return 2; }
    static char report[16384];
    const int rc = q4b_bench_matmul(argv[1], report, sizeof report);
    fputs(report, stdout);
    return rc != 0;
}
