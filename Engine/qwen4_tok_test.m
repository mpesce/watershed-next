// Tokenizer test driver: reads strings (uint32 length + bytes, repeated) from argv[2], writes the
// ids for each (uint32 count + uint32 ids) to argv[3], using the tokenizer.json at argv[1].
// Build: clang -O2 -fobjc-arc -framework Foundation qwen4_tok_test.m -o qwen4_tok_test
#include "qwen4_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: qwen4_tok_test tokenizer.json in.bin out.bin\n"); return 2; }
    static q4_bpe tok;
    char err[512];
    if (q4_bpe_load(&tok, argv[1], err, sizeof err) != 0) { fprintf(stderr, "%s\n", err); return 1; }
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    if (!in || !out) return 1;
    uint32_t len;
    static uint32_t ids[1 << 20];
    while (fread(&len, 4, 1, in) == 1) {
        char *s = malloc(len + 1);
        if (fread(s, 1, len, in) != len) return 1;
        s[len] = 0;
        int n = q4_tok_encode(&tok, s, (int)len, ids, 1 << 20);
        uint32_t un = (uint32_t)n;
        fwrite(&un, 4, 1, out);
        fwrite(ids, 4, un, out);
        free(s);
    }
    fclose(out);
    return 0;
}
