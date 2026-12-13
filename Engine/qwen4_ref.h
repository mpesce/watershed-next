// qwen4_ref.h — Qwen4-35B-A3B (HF qwen4_moe, architecture qwen4_exp): CPU reference forward pass.
//
// float32 throughout, weights read straight from the MLX safetensors shards:
//   dense tensors through mmap, routed experts and engram rows through pread (never resident).
// Processes a chunk of S consecutive tokens layer by layer (prefill), or one token (decode),
// with persistent per-layer state (DeltaNet conv + recurrence, QSA KV + indexer keys, engram
// conv + token history).
//
// The math follows mlx-lm mlx_lm/models/qwen4_exp/layers.py (main @ 3c5fda5 + PR #2140), which
// was cross-checked against transformers 5.26.0 and llama.cpp.
#pragma once

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#import <Foundation/Foundation.h>

#define Q4_MAX_LAYERS 64
#define Q4_MAX_FILES 16
#define Q4_MAX_PLE_HEADS 32
#define Q4_MAX_PLE_SEGS 256  // engram table pieces: one per head, or equal shards

// Fatal error. A library caller (qwen4_api.m) sets q4_die_jmp to get control back instead of an
// exit; the message is left in q4_die_msg.
static jmp_buf *q4_die_jmp;
static char q4_die_msg[512];
static void q4_die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
static void q4_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(q4_die_msg, sizeof q4_die_msg, fmt, ap);
    va_end(ap);
    fprintf(stderr, "qwen4: %s\n", q4_die_msg);
    if (q4_die_jmp) longjmp(*q4_die_jmp, 1);
    exit(1);
}

static void *q4_alloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) q4_die("out of memory allocating %zu bytes", n);
    return p;
}

static inline float bf16f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------------------------
// Config

typedef struct {
    int hidden, n_layers, n_heads, n_kv, head_dim, vocab;
    float eps;
    int n_experts, topk, moe_inter, shared_inter;
    int lin_nk, lin_nv, lin_dk, lin_dv, lin_conv;
    int hc, hc_lowrank;
    int idx_heads, idx_kv, idx_dim, idx_budget, idx_ratio;
    int ngram, heads_per_ngram, ple_dim, ple_conv_k;
    int64_t ngram_base;
    int ple_layer;  // 0-based index of the layer that holds the engram, -1 if none
    int seed;
    double rope_theta;
    int rotary_dim;
    int is_attn[Q4_MAX_LAYERS];
    int eos;  // engram EOS: text_config eos_token_id (first if a list)
    int group_size;
    int out_gate_sigmoid;
} Q4Config;

static int q4_int(NSDictionary *d, NSString *k, int def) {
    id v = d[k];
    return v ? [v intValue] : def;
}

static void q4_load_config(const char *model_dir, Q4Config *c) {
    NSString *path = [NSString stringWithFormat:@"%s/config.json", model_dir];
    NSData *data = [NSData dataWithContentsOfFile:path];
    if (!data) q4_die("cannot read %s", path.UTF8String);
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSString *mt = root[@"model_type"];
    if (![mt isEqualToString:@"qwen4_moe"] && ![mt isEqualToString:@"qwen4_exp"])
        q4_die("model_type %s is not qwen4_moe / qwen4_exp", mt.UTF8String);
    NSDictionary *t = root[@"text_config"] ?: root;
    memset(c, 0, sizeof(*c));
    c->hidden = q4_int(t, @"hidden_size", 0);
    c->n_layers = q4_int(t, @"num_hidden_layers", 0);
    c->n_heads = q4_int(t, @"num_attention_heads", 0);
    c->n_kv = q4_int(t, @"num_key_value_heads", 0);
    c->head_dim = q4_int(t, @"head_dim", 0);
    c->vocab = q4_int(t, @"vocab_size", 0);
    c->eps = [t[@"rms_norm_eps"] floatValue];
    c->n_experts = q4_int(t, @"num_experts", 0);
    c->topk = q4_int(t, @"num_experts_per_tok", 0);
    c->moe_inter = q4_int(t, @"moe_intermediate_size", 0);
    c->shared_inter = q4_int(t, @"shared_expert_intermediate_size", 0);
    c->lin_nk = q4_int(t, @"linear_num_key_heads", 0);
    c->lin_nv = q4_int(t, @"linear_num_value_heads", 0);
    c->lin_dk = q4_int(t, @"linear_key_head_dim", 128);
    c->lin_dv = q4_int(t, @"linear_value_head_dim", 128);
    c->lin_conv = q4_int(t, @"linear_conv_kernel_dim", 4);
    c->hc = q4_int(t, @"hc_count", 0);
    c->hc_lowrank = q4_int(t, @"hc_lowrank", 0);
    c->idx_heads = q4_int(t, @"indexer_n_heads", 0);
    c->idx_kv = q4_int(t, @"indexer_kv_heads", 1);
    c->idx_dim = q4_int(t, @"indexer_head_dim", 0);
    c->idx_budget = q4_int(t, @"indexer_budget", 0);
    c->idx_ratio = q4_int(t, @"indexer_compress_ratio", 0);
    c->ngram = q4_int(t, @"ngram_size", 0);
    c->heads_per_ngram = q4_int(t, @"heads_per_ngram", 0);
    c->ngram_base = [t[@"ngram_vocab_size_base"] longLongValue];
    c->ple_dim = q4_int(t, @"ple_embed_dim", 0);
    c->ple_conv_k = q4_int(t, @"ple_conv_kernel_size", 4);
    c->seed = q4_int(t, @"seed", 1234);  // not in config.json: the reference's default
    NSArray *ple = t[@"ple_layer_ids"];
    c->ple_layer = -1;
    if (ple.count > 1) q4_die("more than one engram layer is not supported");
    if (ple.count == 1) c->ple_layer = [ple[0] intValue] - 1;  // ple_layer_ids counts from 1
    NSDictionary *rp = t[@"rope_parameters"];
    c->rope_theta = [rp[@"rope_theta"] doubleValue];
    double prf = rp[@"partial_rotary_factor"] ? [rp[@"partial_rotary_factor"] doubleValue] : 1.0;
    c->rotary_dim = (int)(c->head_dim * prf);
    NSArray *lt = t[@"layer_types"];
    for (int i = 0; i < c->n_layers; i++) {
        NSString *s = lt ? lt[i] : nil;
        c->is_attn[i] = s ? ([s isEqualToString:@"full_attention"] || [s isEqualToString:@"indexed_attention"])
                          : ((i + 1) % 4 == 0);
    }
    id eos = t[@"eos_token_id"];
    c->eos = [eos isKindOfClass:[NSArray class]] ? [eos[0] intValue] : [eos intValue];
    NSDictionary *q = root[@"quantization"] ?: root[@"quantization_config"];
    c->group_size = q ? q4_int(q, @"group_size", 64) : 64;
    NSString *og = t[@"output_gate_type"] ?: t[@"hidden_act"];
    c->out_gate_sigmoid = [og isEqualToString:@"sigmoid"];
    if (c->n_layers > Q4_MAX_LAYERS) q4_die("too many layers");
    if (c->ngram != 3) q4_die("ngram_size %d: only 3 is implemented", c->ngram);
    if (c->idx_kv != 1) q4_die("indexer_kv_heads %d: only 1 is implemented", c->idx_kv);
}

// ---------------------------------------------------------------------------------------------
// Safetensors store: every model-*.safetensors in the model directory, indexed by name

typedef struct {
    char *name;
    int file;
    uint64_t off;  // absolute file offset of the data
    uint64_t nbytes;
    char dtype[8];
    int ndim;
    int64_t shape[4];
} Q4Tensor;

typedef struct {
    const uint8_t *base;
    size_t len;
} Q4Region;

typedef struct {
    int nfiles;
    int fd[Q4_MAX_FILES];
    uint8_t *map[Q4_MAX_FILES];  // whole-shard mappings; NULL when q4_map_whole_files is 0
    size_t size[Q4_MAX_FILES];
    Q4Tensor *t;
    int nt;
    int *ht;
    int htsize;
    Q4Region *reg;  // every mapping (whole shards or tensor windows), for no-copy Metal buffers
    int nreg, capreg;
    int prefixed;  // some tensor names had the "language_model." prefix, which is stripped
} Q4Store;

// 1: map each shard whole (the Mac default; experts can then be copied from the page cache).
// 0: map only the tensors the forward pass reads through pointers (the always-used ones), each in
// its own page-aligned window, and read experts and engram rows with pread. For iOS apps without
// the extended-virtual-addressing entitlement (not available to free developer teams), whose
// address space cannot hold the 34 GB of shards.
static int q4_map_whole_files = 1;

static void q4_add_region(Q4Store *st, const uint8_t *base, size_t len) {
    if (st->nreg == st->capreg) {
        st->capreg = st->capreg ? 2 * st->capreg : 256;
        st->reg = realloc(st->reg, st->capreg * sizeof(Q4Region));
        if (!st->reg) q4_die("out of memory (regions)");
    }
    st->reg[st->nreg++] = (Q4Region){base, len};
}

static uint32_t q4_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) h = (h ^ (uint8_t)*s++) * 16777619u;
    return h;
}

static void q4_store_open(const char *model_dir, Q4Store *st) {
    memset(st, 0, sizeof(*st));
    NSArray *files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(model_dir) error:nil]
        sortedArrayUsingSelector:@selector(compare:)];
    int cap = 4096;
    st->t = q4_alloc(cap * sizeof(Q4Tensor));
    for (NSString *f in files) {
        if (![f hasPrefix:@"model-"] || ![f hasSuffix:@".safetensors"]) continue;
        if (st->nfiles == Q4_MAX_FILES) q4_die("too many shards");
        int fi = st->nfiles++;
        NSString *p = [NSString stringWithFormat:@"%s/%@", model_dir, f];
        int fd = open(p.UTF8String, O_RDONLY);
        if (fd < 0) q4_die("cannot open %s", p.UTF8String);
        struct stat sb;
        fstat(fd, &sb);
        st->fd[fi] = fd;
        st->size[fi] = sb.st_size;
        uint64_t hlen;
        NSData *hd;
        if (q4_map_whole_files) {
            st->map[fi] = mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
            if (st->map[fi] == MAP_FAILED) q4_die("mmap %s failed", p.UTF8String);
            q4_add_region(st, st->map[fi], sb.st_size);
            memcpy(&hlen, st->map[fi], 8);
            hd = [NSData dataWithBytesNoCopy:st->map[fi] + 8 length:hlen freeWhenDone:NO];
        } else {
            if (pread(fd, &hlen, 8, 0) != 8 || hlen > (uint64_t)sb.st_size) q4_die("bad safetensors header in %s", p.UTF8String);
            NSMutableData *buf = [NSMutableData dataWithLength:hlen];
            if (pread(fd, buf.mutableBytes, hlen, 8) != (ssize_t)hlen) q4_die("cannot read the header of %s", p.UTF8String);
            hd = buf;
        }
        NSDictionary *h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
        if (!h) q4_die("bad safetensors header in %s", p.UTF8String);
        for (NSString *k in h) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            NSDictionary *v = h[k];
            if (st->nt == cap) {
                cap *= 2;
                st->t = realloc(st->t, cap * sizeof(Q4Tensor));
            }
            Q4Tensor *T = &st->t[st->nt++];
            memset(T, 0, sizeof(*T));
            // Unsloth's 7 December 2026 layout (like mlx-vlm saves) prefixes the text model's tensors.
            const char *name = k.UTF8String;
            if (!strncmp(name, "language_model.", 15)) name += 15, st->prefixed = 1;
            T->name = strdup(name);
            T->file = fi;
            NSArray *o = v[@"data_offsets"];
            T->off = 8 + hlen + [o[0] unsignedLongLongValue];
            T->nbytes = [o[1] unsignedLongLongValue] - [o[0] unsignedLongLongValue];
            strncpy(T->dtype, [v[@"dtype"] UTF8String], 7);
            NSArray *sh = v[@"shape"];
            T->ndim = (int)sh.count;
            for (int i = 0; i < T->ndim && i < 4; i++) T->shape[i] = [sh[i] longLongValue];
        }
    }
    if (!st->nfiles) q4_die("no model-*.safetensors in %s", model_dir);
    st->htsize = 1;
    while (st->htsize < st->nt * 4) st->htsize <<= 1;
    st->ht = q4_alloc(st->htsize * sizeof(int));
    for (int i = 0; i < st->htsize; i++) st->ht[i] = -1;
    for (int i = 0; i < st->nt; i++) {
        uint32_t h = q4_hash(st->t[i].name) & (st->htsize - 1);
        while (st->ht[h] >= 0) {
            if (!strcmp(st->t[st->ht[h]].name, st->t[i].name))
                q4_die("tensor %s appears twice: are shards from two layouts in one folder?", st->t[i].name);
            h = (h + 1) & (st->htsize - 1);
        }
        st->ht[h] = i;
    }
}

static Q4Tensor *q4_find(Q4Store *st, const char *name) {
    uint32_t h = q4_hash(name) & (st->htsize - 1);
    while (st->ht[h] >= 0) {
        Q4Tensor *T = &st->t[st->ht[h]];
        if (!strcmp(T->name, name)) return T;
        h = (h + 1) & (st->htsize - 1);
    }
    return NULL;
}

static Q4Tensor *q4_need(Q4Store *st, const char *name) {
    Q4Tensor *T = q4_find(st, name);
    if (!T) q4_die("tensor %s not found", name);
    return T;
}

static const void *q4_ptr(Q4Store *st, Q4Tensor *T) {
    if (st->map[T->file]) return st->map[T->file] + T->off;
    const uint64_t pg = (uint64_t)getpagesize(), start = T->off & ~(pg - 1);
    const size_t len = (size_t)((T->off + T->nbytes - start + pg - 1) & ~(pg - 1));
    uint8_t *w = mmap(NULL, len, PROT_READ, MAP_SHARED, st->fd[T->file], (off_t)start);
    if (w == MAP_FAILED) q4_die("mmap of tensor %s failed", T->name);
    q4_add_region(st, w, len);
    return w + (T->off - start);
}

// A BF16 vector or matrix, converted to float32 once.
static float *q4_f32(Q4Store *st, const char *name, int64_t expect) {
    Q4Tensor *T = q4_need(st, name);
    int64_t n = 1;
    for (int i = 0; i < T->ndim; i++) n *= T->shape[i];
    if (expect >= 0 && n != expect) q4_die("%s has %lld elements, expected %lld", name, n, expect);
    float *out = q4_alloc(n * sizeof(float));
    if (!strcmp(T->dtype, "BF16")) {
        const uint16_t *p = q4_ptr(st, T);
        for (int64_t i = 0; i < n; i++) out[i] = bf16f(p[i]);
    } else if (!strcmp(T->dtype, "F32")) {
        memcpy(out, q4_ptr(st, T), n * 4);
    } else {
        q4_die("%s: unsupported dtype %s", name, T->dtype);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Quantized matrices (MLX affine: packed u32 little-endian bitstream, LSB first; bf16 scales and
// biases per group; w = q * scale + bias)

typedef struct {
    const uint32_t *w;
    const uint16_t *s, *b;
    int out, in, bits, gs;
} QT;

static QT q4_qt_from(const uint32_t *w, const uint16_t *s, const uint16_t *b, int out, int packed, int ngroups, int gs) {
    QT q = {w, s, b, out, ngroups * gs, 0, gs};
    q.bits = packed * 32 / q.in;
    if (q.bits * q.in != packed * 32) q4_die("packed width %d does not fit in_dim %d", packed, q.in);
    return q;
}

static QT q4_qt(Q4Store *st, const char *prefix, int gs, int expect_out, int expect_in) {
    char n[512];
    snprintf(n, sizeof n, "%s.weight", prefix);
    Q4Tensor *W = q4_need(st, n);
    snprintf(n, sizeof n, "%s.scales", prefix);
    Q4Tensor *S = q4_need(st, n);
    snprintf(n, sizeof n, "%s.biases", prefix);
    Q4Tensor *B = q4_need(st, n);
    if (strcmp(W->dtype, "U32") || strcmp(S->dtype, "BF16") || strcmp(B->dtype, "BF16"))
        q4_die("%s: unexpected dtypes %s/%s/%s", prefix, W->dtype, S->dtype, B->dtype);
    QT q = q4_qt_from(q4_ptr(st, W), q4_ptr(st, S), q4_ptr(st, B), (int)W->shape[0], (int)W->shape[1],
                      (int)S->shape[1], gs);
    if ((expect_out && q.out != expect_out) || (expect_in && q.in != expect_in))
        q4_die("%s: shape [%d, %d], expected [%d, %d]", prefix, q.out, q.in, expect_out, expect_in);
    return q;
}

// Dequantize row r of t into dst[t->in].
static void q4_deq_row(const QT *t, int r, float *dst) {
    const int in = t->in, gs = t->gs, ng = in / gs;
    const uint8_t *q = (const uint8_t *)t->w + (size_t)r * in * t->bits / 8;
    const uint16_t *sp = t->s + (size_t)r * ng, *bp = t->b + (size_t)r * ng;
    if (t->bits == 8) {
        for (int g = 0; g < ng; g++) {
            const float sc = bf16f(sp[g]), bi = bf16f(bp[g]);
            const uint8_t *qq = q + g * gs;
            float *d = dst + g * gs;
            for (int j = 0; j < gs; j++) d[j] = (float)qq[j] * sc + bi;
        }
    } else if (t->bits == 4) {
        for (int g = 0; g < ng; g++) {
            const float sc = bf16f(sp[g]), bi = bf16f(bp[g]);
            const uint8_t *qq = q + g * gs / 2;
            float *d = dst + g * gs;
            for (int j = 0; j < gs / 2; j++) {
                d[2 * j] = (float)(qq[j] & 15) * sc + bi;
                d[2 * j + 1] = (float)(qq[j] >> 4) * sc + bi;
            }
        }
    } else {
        const int bits = t->bits;
        const uint32_t mask = (1u << bits) - 1;
        const size_t row_bytes = (size_t)in * bits / 8;
        for (int g = 0; g < ng; g++) {
            const float sc = bf16f(sp[g]), bi = bf16f(bp[g]);
            for (int j = 0; j < gs; j++) {
                const size_t bit = (size_t)(g * gs + j) * bits, byte = bit >> 3;
                uint64_t v = 0;
                size_t n = row_bytes - byte < 8 ? row_bytes - byte : 8;
                memcpy(&v, q + byte, n);
                dst[g * gs + j] = (float)((uint32_t)(v >> (bit & 7)) & mask) * sc + bi;
            }
        }
    }
}

// Y[S][out] = X[S][in] . W^T
static void q4_matmul(const QT *t, const float *X, int S, float *Y) {
    const int in = t->in, out = t->out;
    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (S <= 2) {
        const int RB = 32;
        dispatch_apply((out + RB - 1) / RB, gq, ^(size_t bi) {
            float *buf = malloc(in * sizeof(float));
            int r1 = (int)(bi + 1) * RB < out ? (int)(bi + 1) * RB : out;
            for (int r = (int)bi * RB; r < r1; r++) {
                q4_deq_row(t, r, buf);
                for (int s = 0; s < S; s++) {
                    float acc;
                    vDSP_dotpr(buf, 1, X + (size_t)s * in, 1, &acc, in);
                    Y[(size_t)s * out + r] = acc;
                }
            }
            free(buf);
        });
        return;
    }
    size_t chunk = ((size_t)1 << 24) / in;
    if (chunk < 64) chunk = 64;
    if (chunk > (size_t)out) chunk = out;
    float *W = malloc(chunk * in * sizeof(float));
    if (!W) q4_die("out of memory in matmul");
    for (int r0 = 0; r0 < out; r0 += (int)chunk) {
        int n = out - r0 < (int)chunk ? out - r0 : (int)chunk;
        dispatch_apply(n, gq, ^(size_t i) { q4_deq_row(t, r0 + (int)i, W + i * in); });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, S, n, in, 1.f, X, in, W, in, 0.f, Y + r0, out);
    }
    free(W);
}

// Y[S][out] = X[S][in] . W^T for a float32 matrix W[out][in]
static void q4_matmul_f32(const float *W, int out, int in, const float *X, int S, float *Y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, S, out, in, 1.f, X, in, W, in, 0.f, Y, out);
}

// ---------------------------------------------------------------------------------------------
// Small ops

static inline float q4_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static inline float q4_silu(float x) { return x / (1.f + expf(-x)); }
static inline float q4_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// y = x * rsqrt(mean(x^2) + eps) * w   (w may be NULL)
static void q4_rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float r = (float)(1.0 / sqrt(ss / n + eps));
    if (w)
        for (int i = 0; i < n; i++) y[i] = x[i] * r * w[i];
    else
        for (int i = 0; i < n; i++) y[i] = x[i] * r;
}

// Non-traditional (rotate-half) RoPE on the first `rd` dims of x, at position `pos`.
static void q4_rope(float *x, int rd, double pos, double theta) {
    const int half = rd / 2;
    for (int i = 0; i < half; i++) {
        double inv = pow(theta, -2.0 * i / rd);
        double a = pos * inv;
        float c = (float)cos(a), s = (float)sin(a);
        float x1 = x[i], x2 = x[i + half];
        x[i] = x1 * c - x2 * s;
        x[i + half] = x1 * s + x2 * c;
    }
}

// ---------------------------------------------------------------------------------------------
// Model

typedef struct {
    QT down, up;    // input_mix_weight_down (hc*d -> lowrank [+ hc]), input_mix_weight_up (lowrank -> hc*d)
    QT inj;         // block_inject_weight (hc*d -> hc): the inject rows, when stored apart (split)
    float *norm_w;  // hc_norm weight [hc*d], folded 1 + w (see q4_fold_norms)
    int combine;    // has the inject rows
    int split;      // combines, with the inject rows in inj rather than as the last hc rows of down
} Q4HC;

// One stacked expert projection on disk: expert e's weight/scales/biases at off + e * stride.
typedef struct {
    int file;
    uint64_t w_off, s_off, b_off, w_stride, s_stride, b_stride;
    int out, packed, ngroups;
} Q4ExpertProj;

typedef struct {
    // token mixer
    QT qkv, z, a, b, out_proj;  // DeltaNet
    float *conv_w, *A_log, *dt_bias, *gnorm_w;
    QT q, k, v, o, idx_qk;  // QSA
    float *q_norm, *k_norm, *iq_norm, *ik_norm;
    // MoE
    float *router;  // [n_experts][hidden] float32
    QT sh_gate, sh_up, sh_down, sh_gate_score;
    Q4ExpertProj ex[3];  // gate, up, down
    uint64_t expert_bytes;
    // gated residual
    Q4HC hc_attn, hc_mlp;
} Q4Layer;

typedef struct {
    QT key_proj, value_proj;
    float *norm_key, *norm_query, *norm_conv, *conv_w;  // conv_w [hc*d][k]
    int n_heads, head_dim;
    int64_t sizes[Q4_MAX_PLE_HEADS];
    uint64_t mult[3];
    int packed, ngroups, bits;  // one row; the same in every head
    // Where row r of head h is: one table per head (seg_rows 0: segment h, row r), or, in Unsloth's
    // 7 December 2026 layout, row start[h] + r of one table cut into shards of seg_rows rows.
    int64_t start[Q4_MAX_PLE_HEADS], seg_rows;
    int nseg;
    struct {
        int file;
        uint64_t w_off, s_off, b_off;
    } seg[Q4_MAX_PLE_SEGS];
} Q4Engram;

// File and byte offsets of row r of engram head h.
static inline void q4_engram_loc(const Q4Engram *E, int h, int64_t r, int *file, uint64_t *wo, uint64_t *so, uint64_t *bo) {
    int64_t s = h, local = r;
    if (E->seg_rows) {
        const int64_t g = E->start[h] + r;
        s = g / E->seg_rows, local = g % E->seg_rows;
    }
    const uint64_t wb = (uint64_t)E->packed * 4, sb = (uint64_t)E->ngroups * 2;
    *file = E->seg[s].file;
    *wo = E->seg[s].w_off + (uint64_t)local * wb;
    *so = E->seg[s].s_off + (uint64_t)local * sb;
    *bo = E->seg[s].b_off + (uint64_t)local * sb;
}

typedef struct {
    Q4Config c;
    Q4Store st;
    QT embed, lm_head;
    Q4HC mixer;
    Q4Layer L[Q4_MAX_LAYERS];
    Q4Engram ple;
} Q4Model;

// splitmix64 and the n-gram hash constants (mlx-lm layers.py; checked against the checkpoint).
#define Q4_MASK64 0xFFFFFFFFFFFFFFFFull
static uint64_t q4_splitmix64(uint64_t v) {
    v = v + 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

static int q4_is_prime(int64_t v) {
    if (v < 2) return 0;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return 0;
    return 1;
}

static void q4_load_hc(Q4Model *m, Q4HC *h, const char *prefix, int combine) {
    const Q4Config *c = &m->c;
    char n[256];
    const int hcd = c->hc * c->hidden;
    snprintf(n, sizeof n, "%s.block_inject_weight.weight", prefix);
    h->split = combine && q4_find(&m->st, n);  // Unsloth's 7 December 2026 layout stores the inject rows apart
    if (h->split) {
        snprintf(n, sizeof n, "%s.block_inject_weight", prefix);
        h->inj = q4_qt(&m->st, n, c->group_size, c->hc, hcd);
    }
    snprintf(n, sizeof n, "%s.input_mix_weight_down", prefix);
    h->down = q4_qt(&m->st, n, c->group_size, c->hc_lowrank + (combine && !h->split ? c->hc : 0), hcd);
    snprintf(n, sizeof n, "%s.input_mix_weight_up", prefix);
    h->up = q4_qt(&m->st, n, c->group_size, hcd, c->hc_lowrank);
    snprintf(n, sizeof n, "%s.hc_norm.weight", prefix);
    h->norm_w = q4_f32(&m->st, n, hcd);
    h->combine = combine;
}

static void q4_load_expert_proj(Q4Model *m, Q4ExpertProj *e, const char *prefix, int out, int in) {
    char n[256];
    Q4Tensor *T[3];
    const char *sfx[3] = {"weight", "scales", "biases"};
    for (int i = 0; i < 3; i++) {
        snprintf(n, sizeof n, "%s.%s", prefix, sfx[i]);
        T[i] = q4_need(&m->st, n);
        if (T[i]->ndim != 3 || T[i]->shape[0] != m->c.n_experts) q4_die("%s: not a stacked expert tensor", n);
        if (T[i]->file != T[0]->file) q4_die("%s: parts in different shards", prefix);
    }
    e->file = T[0]->file;
    e->out = (int)T[0]->shape[1];
    e->packed = (int)T[0]->shape[2];
    e->ngroups = (int)T[1]->shape[2];
    if (e->out != out || e->ngroups * m->c.group_size != in) q4_die("%s: unexpected shape", prefix);
    e->w_off = T[0]->off;
    e->s_off = T[1]->off;
    e->b_off = T[2]->off;
    e->w_stride = T[0]->nbytes / m->c.n_experts;
    e->s_stride = T[1]->nbytes / m->c.n_experts;
    e->b_stride = T[2]->nbytes / m->c.n_experts;
}

// An int64 vector stored with the checkpoint must equal what the engine computes (absent: nothing to check).
static void q4_check_i64(Q4Store *st, const char *prefix, const char *name, const int64_t *expect, int n) {
    char k[320];
    snprintf(k, sizeof k, "%s.%s", prefix, name);
    Q4Tensor *T = q4_find(st, k);
    if (!T) return;
    if (strcmp(T->dtype, "I64") || T->nbytes != (uint64_t)n * 8 || n > 64) q4_die("%s: expected %d int64 values", k, n);
    int64_t v[64];
    memcpy(v, q4_ptr(st, T), (size_t)n * 8);
    for (int i = 0; i < n; i++)
        if (v[i] != expect[i])
            q4_die("%s[%d] is %lld, but the engine computes %lld: check the hash seed and table sizes", k, i, (long long)v[i],
                   (long long)expect[i]);
}

// Norm weights. mlx-lm saves the ten kinds below folded: the stored value is the scale, 1 + w. HF, mlx-vlm and
// Unsloth's 7 December 2026 layout store w. Nothing in the files says which, so the "language_model." prefix
// marks the unfolded layout, cross-checked against the QSA q/k norms (about 1.2 folded, 0.2 unfolded in every
// build seen); if the two disagree, refuse rather than guess. linear_attn.norm is a plain scale in both.
static void q4_fold_norms(Q4Model *m) {
    const Q4Config *c = &m->c;
    const int hcd = c->hc * c->hidden;
    double sum = 0;
    int64_t cnt = 0;
    for (int l = 0; l < c->n_layers; l++) {
        const Q4Layer *L = &m->L[l];
        if (!c->is_attn[l]) continue;
        for (int i = 0; i < c->head_dim; i++) sum += L->q_norm[i] + L->k_norm[i], cnt += 2;
        for (int i = 0; i < c->idx_dim; i++) sum += L->iq_norm[i] + L->ik_norm[i], cnt += 2;
    }
    if (!cnt) q4_die("no attention layers to check the norm weights against");
    const double mean = sum / (double)cnt;
    const int unfolded = mean < 0.7;
    if (unfolded != m->st.prefixed)
        q4_die("can't tell how this checkpoint stores its norm weights: its tensor names suggest %s, but the attention "
               "norms average %.3f, which suggests %s", m->st.prefixed ? "w" : "1 + w", mean, unfolded ? "w" : "1 + w");
    if (!unfolded) return;
#define Q4_PLUS1(p, n)                                                        \
    do {                                                                      \
        for (int64_t i_ = 0; i_ < (int64_t)(n); i_++) (p)[i_] += 1.0f;        \
    } while (0)
    Q4_PLUS1(m->mixer.norm_w, hcd);
    for (int l = 0; l < c->n_layers; l++) {
        Q4Layer *L = &m->L[l];
        Q4_PLUS1(L->hc_attn.norm_w, hcd);
        Q4_PLUS1(L->hc_mlp.norm_w, hcd);
        if (!c->is_attn[l]) continue;
        Q4_PLUS1(L->q_norm, c->head_dim);
        Q4_PLUS1(L->k_norm, c->head_dim);
        Q4_PLUS1(L->iq_norm, c->idx_dim);
        Q4_PLUS1(L->ik_norm, c->idx_dim);
    }
    if (c->ple_layer >= 0) {
        Q4_PLUS1(m->ple.norm_key, hcd);
        Q4_PLUS1(m->ple.norm_query, hcd);
        Q4_PLUS1(m->ple.norm_conv, hcd);
    }
#undef Q4_PLUS1
}

static void q4_load(Q4Model *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    q4_load_config(dir, &m->c);
    q4_store_open(dir, &m->st);
    Q4Config *c = &m->c;
    const int gs = c->group_size, d = c->hidden;
    char p[256], n[320];
    m->embed = q4_qt(&m->st, "model.embed_tokens", gs, c->vocab, d);
    m->lm_head = q4_qt(&m->st, "lm_head", gs, c->vocab, d);
    q4_load_hc(m, &m->mixer, "model.hyper_connection_mixer", 0);
    const int kd = c->lin_nk * c->lin_dk, vd = c->lin_nv * c->lin_dv, conv_dim = 2 * kd + vd;
    for (int l = 0; l < c->n_layers; l++) {
        Q4Layer *L = &m->L[l];
        snprintf(p, sizeof p, "model.layers.%d", l);
        if (c->is_attn[l]) {
#define QT_(field, name, o, i) snprintf(n, sizeof n, "%s.self_attn." name, p), L->field = q4_qt(&m->st, n, gs, o, i)
            QT_(q, "q_proj", 2 * c->n_heads * c->head_dim, d);
            QT_(k, "k_proj", c->n_kv * c->head_dim, d);
            QT_(v, "v_proj", c->n_kv * c->head_dim, d);
            QT_(o, "o_proj", d, c->n_heads * c->head_dim);
            QT_(idx_qk, "indexer.index_qk_proj", (c->idx_heads + c->idx_kv) * c->idx_dim, d);
#undef QT_
            snprintf(n, sizeof n, "%s.self_attn.q_norm.weight", p), L->q_norm = q4_f32(&m->st, n, c->head_dim);
            snprintf(n, sizeof n, "%s.self_attn.k_norm.weight", p), L->k_norm = q4_f32(&m->st, n, c->head_dim);
            snprintf(n, sizeof n, "%s.self_attn.indexer.q_layernorm.weight", p), L->iq_norm = q4_f32(&m->st, n, c->idx_dim);
            snprintf(n, sizeof n, "%s.self_attn.indexer.k_layernorm.weight", p), L->ik_norm = q4_f32(&m->st, n, c->idx_dim);
        } else {
#define QT_(field, name, o, i) snprintf(n, sizeof n, "%s.linear_attn." name, p), L->field = q4_qt(&m->st, n, gs, o, i)
            QT_(qkv, "in_proj_qkv", conv_dim, d);
            QT_(z, "in_proj_z", vd, d);
            QT_(a, "in_proj_a", c->lin_nv, d);
            QT_(b, "in_proj_b", c->lin_nv, d);
            QT_(out_proj, "out_proj", d, vd);
#undef QT_
            snprintf(n, sizeof n, "%s.linear_attn.conv1d.weight", p), L->conv_w = q4_f32(&m->st, n, (int64_t)conv_dim * c->lin_conv);
            snprintf(n, sizeof n, "%s.linear_attn.A_log", p), L->A_log = q4_f32(&m->st, n, c->lin_nv);
            snprintf(n, sizeof n, "%s.linear_attn.dt_bias", p), L->dt_bias = q4_f32(&m->st, n, c->lin_nv);
            snprintf(n, sizeof n, "%s.linear_attn.norm.weight", p), L->gnorm_w = q4_f32(&m->st, n, c->lin_dv);
        }
        snprintf(n, sizeof n, "%s.mlp.gate.weight", p), L->router = q4_f32(&m->st, n, (int64_t)c->n_experts * d);
#define QT_(field, name, o, i) snprintf(n, sizeof n, "%s.mlp." name, p), L->field = q4_qt(&m->st, n, gs, o, i)
        QT_(sh_gate, "shared_expert.gate_proj", c->shared_inter, d);
        QT_(sh_up, "shared_expert.up_proj", c->shared_inter, d);
        QT_(sh_down, "shared_expert.down_proj", d, c->shared_inter);
        QT_(sh_gate_score, "shared_expert_gate", 1, d);
#undef QT_
        snprintf(n, sizeof n, "%s.mlp.switch_mlp.gate_proj", p), q4_load_expert_proj(m, &L->ex[0], n, c->moe_inter, d);
        snprintf(n, sizeof n, "%s.mlp.switch_mlp.up_proj", p), q4_load_expert_proj(m, &L->ex[1], n, c->moe_inter, d);
        snprintf(n, sizeof n, "%s.mlp.switch_mlp.down_proj", p), q4_load_expert_proj(m, &L->ex[2], n, d, c->moe_inter);
        L->expert_bytes = 0;
        for (int i = 0; i < 3; i++) L->expert_bytes += L->ex[i].w_stride + L->ex[i].s_stride + L->ex[i].b_stride;
        snprintf(n, sizeof n, "%s.attn_hyper_connection", p), q4_load_hc(m, &L->hc_attn, n, 1);
        snprintf(n, sizeof n, "%s.mlp_hyper_connection", p), q4_load_hc(m, &L->hc_mlp, n, 1);
    }
    if (c->ple_layer >= 0) {
        Q4Engram *E = &m->ple;
        const int hcd = c->hc * d;
        snprintf(p, sizeof p, "model.layers.%d.ple", c->ple_layer);
        snprintf(n, sizeof n, "%s.key_proj", p), E->key_proj = q4_qt(&m->st, n, gs, hcd, c->ple_dim);
        snprintf(n, sizeof n, "%s.value_proj", p), E->value_proj = q4_qt(&m->st, n, gs, d, c->ple_dim);
        snprintf(n, sizeof n, "%s.norm_key.weight", p), E->norm_key = q4_f32(&m->st, n, hcd);
        snprintf(n, sizeof n, "%s.norm_query.weight", p), E->norm_query = q4_f32(&m->st, n, hcd);
        snprintf(n, sizeof n, "%s.norm_conv.weight", p), E->norm_conv = q4_f32(&m->st, n, hcd);
        snprintf(n, sizeof n, "%s.conv1d.weight", p), E->conv_w = q4_f32(&m->st, n, (int64_t)hcd * c->ple_conv_k);
        E->n_heads = (c->ngram - 1) * c->heads_per_ngram;
        E->head_dim = c->ple_dim / E->n_heads;
        if (E->n_heads > Q4_MAX_PLE_HEADS) q4_die("too many engram heads");
        // Head sizes: consecutive primes after ngram_base - 1 (ple_index 0: the only engram layer).
        int64_t prime = c->ngram_base - 1;
        for (int h = 0; h < E->n_heads; h++) {
            do prime++; while (!q4_is_prime(prime));
            E->sizes[h] = prime;
        }
        // Odd multipliers small enough that token * multiplier fits in int64.
        const uint64_t half = (uint64_t)(((1ull << 63) - 1) / (uint64_t)c->vocab / 2);
        const uint64_t seed = (uint64_t)c->seed + 10007ull * 0;
        for (int i = 0; i < c->ngram; i++)
            E->mult[i] = 2 * (q4_splitmix64(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) % half) + 1;
        // The table: one tensor per head, or (Unsloth's 7 December 2026 layout) the heads' rows end to end in
        // equal shards, stored with the head offsets, sizes and hash multipliers, which must match ours.
        snprintf(n, sizeof n, "%s.ple_embedding.ngram_embedding.weight_scale", p);
        if (q4_find(&m->st, n)) q4_die("%s: an engram weight scale isn't supported", n);
        snprintf(n, sizeof n, "%s.ple_embedding.ngram_embedding.0.weight", p);
        const int per_head = q4_find(&m->st, n) != NULL;
        int64_t total = 0;
        for (int h = 0; h < E->n_heads; h++) E->start[h] = total, total += E->sizes[h];
        int nseg = E->n_heads;
        if (!per_head) {
            q4_check_i64(&m->st, p, "ple_embedding.ngram_heads_offsets", E->start, E->n_heads);
            q4_check_i64(&m->st, p, "ple_embedding.ngram_heads_vocab_sizes", E->sizes, E->n_heads);
            int64_t mult[3];
            for (int i = 0; i < c->ngram && i < 3; i++) mult[i] = (int64_t)E->mult[i];
            q4_check_i64(&m->st, p, "ple_embedding.layer_multipliers", mult, c->ngram);
            for (nseg = 0;; nseg++) {
                snprintf(n, sizeof n, "%s.ple_embedding.ngram_embedding.shards.%d.weight", p, nseg);
                if (!q4_find(&m->st, n)) break;
            }
        }
        if (nseg < 1 || nseg > Q4_MAX_PLE_SEGS) q4_die("%s: %d engram table pieces", p, nseg);
        E->nseg = nseg;
        for (int s = 0; s < nseg; s++) {
            Q4Tensor *T[3];
            const char *sfx[3] = {"weight", "scales", "biases"};
            for (int i = 0; i < 3; i++) {
                if (per_head) snprintf(n, sizeof n, "%s.ple_embedding.ngram_embedding.%d.%s", p, s, sfx[i]);
                else snprintf(n, sizeof n, "%s.ple_embedding.ngram_embedding.shards.%d.%s", p, s, sfx[i]);
                T[i] = q4_need(&m->st, n);
                if (T[i]->shape[0] != T[0]->shape[0]) q4_die("%s: row count differs from its weights", n);
            }
            const int64_t rows = T[0]->shape[0];
            if (per_head && rows != E->sizes[s]) q4_die("%s: %lld rows, hash expects %lld", n, rows, E->sizes[s]);
            if (!per_head && s == 0) E->seg_rows = rows;
            if (!per_head && rows != E->seg_rows) q4_die("%s: engram shards of different sizes", n);
            const int packed = (int)T[0]->shape[1], ngroups = (int)T[1]->shape[1];
            if (s == 0) E->packed = packed, E->ngroups = ngroups, E->bits = packed * 32 / (ngroups * gs);
            if (packed != E->packed || ngroups != E->ngroups) q4_die("%s: row format differs between engram tables", n);
            E->seg[s].file = T[0]->file;
            E->seg[s].w_off = T[0]->off;
            E->seg[s].s_off = T[1]->off;
            E->seg[s].b_off = T[2]->off;
        }
        if (E->ngroups * gs != E->head_dim) q4_die("engram rows: width mismatch");
        if (E->packed * 4 > 512 || E->ngroups > 16) q4_die("engram rows wider than the row buffers");
        if (!per_head && (int64_t)nseg * E->seg_rows < total)
            q4_die("engram table: %lld rows in %d shards, the heads need %lld", (long long)nseg * E->seg_rows, nseg, (long long)total);
    }
    q4_fold_norms(m);
    if (m->st.prefixed)
        fprintf(stderr, "qwen4: prefixed layout: inject rows %s, engram table in %d %s, norm weights stored as w (1 added)\n",
                m->L[0].hc_attn.split ? "split" : "combined", m->ple.nseg, m->ple.seg_rows ? "shards" : "per-head tables");
}

// ---------------------------------------------------------------------------------------------
// Persistent per-sequence state

typedef struct {
    float *conv;  // [(k-1)][conv_dim]
    float *ssm;   // [nv][dv][dk]
} Q4GDNState;

typedef struct {
    int cap;
    float *k, *v;  // [cap][n_kv*head_dim], after norm + RoPE (k)
    float *raw;    // [cap][idx_dim] raw indexer keys
    float *bk;     // [cap/ratio][idx_dim] block keys (norm + RoPE), valid for complete blocks
} Q4QSAState;

typedef struct {
    int pos;  // tokens processed so far
    Q4GDNState gdn[Q4_MAX_LAYERS];
    Q4QSAState qsa[Q4_MAX_LAYERS];
    float *ple_conv;  // [(k-1)*dilation][hc*d]
    int ple_prev[2];  // the two previous tokens (t-1, t-2) as the hash sees them
} Q4State;

static void q4_state_init(Q4Model *m, Q4State *s, int cap) {
    const Q4Config *c = &m->c;
    memset(s, 0, sizeof(*s));
    const int conv_dim = 2 * c->lin_nk * c->lin_dk + c->lin_nv * c->lin_dv;
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_attn[l]) {
            Q4QSAState *q = &s->qsa[l];
            q->cap = cap;
            q->k = q4_alloc((size_t)cap * c->n_kv * c->head_dim * sizeof(float));
            q->v = q4_alloc((size_t)cap * c->n_kv * c->head_dim * sizeof(float));
            q->raw = q4_alloc((size_t)cap * c->idx_dim * sizeof(float));
            q->bk = q4_alloc((size_t)(cap / c->idx_ratio + 1) * c->idx_dim * sizeof(float));
        } else {
            s->gdn[l].conv = q4_alloc((size_t)(c->lin_conv - 1) * conv_dim * sizeof(float));
            s->gdn[l].ssm = q4_alloc((size_t)c->lin_nv * c->lin_dv * c->lin_dk * sizeof(float));
        }
    }
    s->ple_conv = q4_alloc((size_t)(c->ple_conv_k - 1) * c->ngram * c->hc * c->hidden * sizeof(float));
    s->ple_prev[0] = s->ple_prev[1] = c->eos;
}

// ---------------------------------------------------------------------------------------------
// Dumps (for parity checks against the oracle; names match oracle/qwen4_oracle.py)

typedef struct {
    const char *dir;
    int npos;
    int *pos;           // absolute positions to dump, ascending
    int *router;        // [S][n_layers][topk], sorted by weight (descending)
    int64_t *engram;    // [S][n_heads]
    int *qsa[Q4_MAX_LAYERS];  // [S][topk_blocks], ascending, -1 padded
    int S;
} Q4Dump;

static void q4_dump_rows(Q4Dump *D, const char *name, const float *a, int S, int dim, int pos0) {
    if (!D || !D->dir) return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", D->dir, name);
    FILE *f = fopen(path, "ab");
    if (!f) q4_die("cannot write %s", path);
    for (int i = 0; i < D->npos; i++) {
        int p = D->pos[i] - pos0;
        if (p >= 0 && p < S) fwrite(a + (size_t)p * dim, sizeof(float), dim, f);
    }
    fclose(f);
}

static void q4_write_file(const char *dir, const char *name, const void *data, size_t bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) q4_die("cannot write %s", path);
    fwrite(data, 1, bytes, f);
    fclose(f);
}

// ---------------------------------------------------------------------------------------------
// Gated residual (hyper-connections)

// x[S][d] = mean over streams of (sigmoid(up(silu(down(n)[:lr] / hc))) * n), n = per-stream RMSNorm(h);
// inject[S][hc] = 2 * sigmoid(down(n)[lr:] / hc) when the HC combines.
static void q4_hc(Q4Model *m, Q4HC *H, const float *h, int S, float *x, float *inject) {
    const Q4Config *c = &m->c;
    const int d = c->hidden, hc = c->hc, hcd = hc * d, lr = c->hc_lowrank, nd = H->down.out + (H->split ? H->inj.out : 0);
    const float eps = c->eps;
    float *nrm = q4_alloc((size_t)S * hcd * 4), *dn = q4_alloc((size_t)S * nd * 4);
    float *t = q4_alloc((size_t)S * lr * 4), *w = q4_alloc((size_t)S * hcd * 4);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s) {
        for (int st = 0; st < hc; st++)
            q4_rmsnorm(h + s * hcd + st * d, H->norm_w + st * d, d, eps, nrm + s * hcd + st * d);
    });
    if (H->split) {  // the down rows, then the inject rows, as the combined tensor orders them
        float *a = q4_alloc((size_t)S * lr * 4), *b = q4_alloc((size_t)S * hc * 4);
        q4_matmul(&H->down, nrm, S, a);
        q4_matmul(&H->inj, nrm, S, b);
        for (size_t s = 0; s < (size_t)S; s++) {
            memcpy(dn + s * nd, a + s * lr, (size_t)lr * 4);
            memcpy(dn + s * nd + lr, b + s * hc, (size_t)hc * 4);
        }
        free(a), free(b);
    } else {
        q4_matmul(&H->down, nrm, S, dn);
    }
    for (size_t s = 0; s < (size_t)S; s++)
        for (int j = 0; j < lr; j++) t[s * lr + j] = q4_silu(dn[s * nd + j] / (float)hc);
    q4_matmul(&H->up, t, S, w);
    for (size_t s = 0; s < (size_t)S; s++) {
        for (int j = 0; j < d; j++) {
            float acc = 0;
            for (int st = 0; st < hc; st++) acc += q4_sigmoid(w[s * hcd + st * d + j]) * nrm[s * hcd + st * d + j];
            x[s * d + j] = acc / (float)hc;
        }
        if (inject && H->combine)
            for (int st = 0; st < hc; st++) inject[s * hc + st] = 2.f * q4_sigmoid(dn[s * nd + lr + st] / (float)hc);
    }
    free(nrm), free(dn), free(t), free(w);
}

static void q4_inject(const Q4Config *c, float *h, const float *x, const float *inject, int S) {
    const int d = c->hidden, hc = c->hc;
    for (size_t s = 0; s < (size_t)S; s++)
        for (int st = 0; st < hc; st++) {
            float *hs = h + s * hc * d + st * d;
            const float k = inject[s * hc + st];
            for (int j = 0; j < d; j++) hs[j] += x[s * d + j] * k;
        }
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet

static void q4_gdn(Q4Model *m, int l, Q4GDNState *g, const float *x, int S, float *out) {
    const Q4Config *c = &m->c;
    Q4Layer *L = &m->L[l];
    const int nk = c->lin_nk, nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv, K = c->lin_conv;
    const int kd = nk * dk, vd = nv * dv, cd = 2 * kd + vd;
    float *qkv = q4_alloc((size_t)S * cd * 4), *z = q4_alloc((size_t)S * vd * 4);
    float *a = q4_alloc((size_t)S * nv * 4), *b = q4_alloc((size_t)S * nv * 4);
    q4_matmul(&L->qkv, x, S, qkv);
    q4_matmul(&L->z, x, S, z);
    q4_matmul(&L->a, x, S, a);
    q4_matmul(&L->b, x, S, b);
    // Depthwise causal conv over [state; qkv], then SiLU.
    float *win = q4_alloc((size_t)(K - 1 + S) * cd * 4), *co = q4_alloc((size_t)S * cd * 4);
    memcpy(win, g->conv, (size_t)(K - 1) * cd * 4);
    memcpy(win + (size_t)(K - 1) * cd, qkv, (size_t)S * cd * 4);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int ch = 0; ch < cd; ch++) {
            float acc = 0;
            for (int k = 0; k < K; k++) acc += L->conv_w[ch * K + k] * win[(t + k) * cd + ch];
            co[t * cd + ch] = q4_silu(acc);
        }
    });
    memcpy(g->conv, win + (size_t)S * cd, (size_t)(K - 1) * cd * 4);
    // L2-normalise q and k per head (as rms_norm with eps / dk), fold dk^-0.5 into q.
    const float inv = 1.f / sqrtf((float)dk), rms_eps = 1e-6f * (inv * inv);
    for (size_t t = 0; t < (size_t)S; t++)
        for (int h = 0; h < nk; h++) {
            float *q = co + t * cd + h * dk, *k = co + t * cd + kd + h * dk;
            q4_rmsnorm(q, NULL, dk, rms_eps, q);
            for (int i = 0; i < dk; i++) q[i] *= inv * inv;
            q4_rmsnorm(k, NULL, dk, rms_eps, k);
            for (int i = 0; i < dk; i++) k[i] *= inv;
        }
    float *y = q4_alloc((size_t)S * vd * 4);
    const int rep = nv / nk;
    dispatch_apply(nv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h) {
        float *state = g->ssm + h * dv * dk;
        const int kh = (int)h / rep;
        const float A = expf(L->A_log[h]);
        for (int t = 0; t < S; t++) {
            const float *q = co + (size_t)t * cd + kh * dk, *k = co + (size_t)t * cd + kd + kh * dk;
            const float *v = co + (size_t)t * cd + 2 * kd + h * dv;
            const float gt = expf(-A * q4_softplus(a[(size_t)t * nv + h] + L->dt_bias[h]));
            const float bt = q4_sigmoid(b[(size_t)t * nv + h]);
            for (int vi = 0; vi < dv; vi++) {
                float *row = state + vi * dk;
                float mem = 0;
                for (int i = 0; i < dk; i++) {
                    row[i] *= gt;
                    mem += row[i] * k[i];
                }
                const float delta = (v[vi] - mem) * bt;
                float o = 0;
                for (int i = 0; i < dk; i++) {
                    row[i] += k[i] * delta;
                    o += row[i] * q[i];
                }
                y[(size_t)t * vd + h * dv + vi] = o;
            }
        }
    });
    // Gated RMSNorm per head: rms_norm(y_h, w) * act(z_h).
    for (size_t t = 0; t < (size_t)S; t++)
        for (int h = 0; h < nv; h++) {
            float *yh = y + t * vd + h * dv;
            const float *zh = z + t * vd + h * dv;
            q4_rmsnorm(yh, L->gnorm_w, dv, c->eps, yh);
            for (int i = 0; i < dv; i++) yh[i] *= c->out_gate_sigmoid ? q4_sigmoid(zh[i]) : q4_silu(zh[i]);
        }
    q4_matmul(&L->out_proj, y, S, out);
    free(qkv), free(z), free(a), free(b), free(win), free(co), free(y);
}

// ---------------------------------------------------------------------------------------------
// QSA: indexed sparse attention

typedef struct {
    float s;
    int n;
} Q4Score;

static int q4_score_cmp(const void *x, const void *y) {
    const Q4Score *a = x, *b = y;
    if (a->s != b->s) return a->s > b->s ? -1 : 1;  // higher score first
    return a->n - b->n;                              // then lower block index
}

static int q4_int_cmp(const void *x, const void *y) { return *(const int *)x - *(const int *)y; }

// Forced QSA selection (parity bisection): another implementation's blocks per query, [n][KB]
// ascending, for each QSA layer. Overrides are logged with the score gap.
static const int *q4_force_qsa[Q4_MAX_LAYERS];
static int q4_force_qsa_n = 0;
static int q4_qsa_flips = 0;
static double q4_qsa_max_gap = 0;

static void q4_qsa(Q4Model *m, int l, Q4QSAState *qs, int pos0, const float *x, int S, float *out, int *sel_dump) {
    const Q4Config *c = &m->c;
    Q4Layer *L = &m->L[l];
    const int H = c->n_heads, KV = c->n_kv, D = c->head_dim, rd = c->rotary_dim;
    const int IH = c->idx_heads, ID = c->idx_dim, R = c->idx_ratio, KB = c->idx_budget / R;
    if (pos0 + S > qs->cap) q4_die("QSA cache full (%d)", qs->cap);
    float *qf = q4_alloc((size_t)S * 2 * H * D * 4), *kk = q4_alloc((size_t)S * KV * D * 4);
    float *vv = q4_alloc((size_t)S * KV * D * 4), *iqk = q4_alloc((size_t)S * (IH + 1) * ID * 4);
    q4_matmul(&L->q, x, S, qf);
    q4_matmul(&L->k, x, S, kk);
    q4_matmul(&L->v, x, S, vv);
    q4_matmul(&L->idx_qk, x, S, iqk);
    const double theta = c->rope_theta;
    for (int t = 0; t < S; t++) {
        const int p = pos0 + t;
        for (int g = 0; g < KV; g++) {
            float *kd = qs->k + (size_t)p * KV * D + g * D;
            q4_rmsnorm(kk + (size_t)t * KV * D + g * D, L->k_norm, D, c->eps, kd);
            q4_rope(kd, rd, p, theta);
            memcpy(qs->v + (size_t)p * KV * D + g * D, vv + (size_t)t * KV * D + g * D, D * 4);
        }
        memcpy(qs->raw + (size_t)p * ID, iqk + (size_t)t * (IH + 1) * ID + IH * ID, ID * 4);
        if (p % R == R - 1) {  // a block completes: mean of the raw keys, norm, RoPE at its first position
            const int n = p / R;
            float mean[ID];
            for (int j = 0; j < ID; j++) {
                float s = 0;
                for (int r = 0; r < R; r++) s += qs->raw[(size_t)(n * R + r) * ID + j];
                mean[j] = s / (float)R;
            }
            float *bk = qs->bk + (size_t)n * ID;
            q4_rmsnorm(mean, L->ik_norm, ID, c->eps, bk);
            q4_rope(bk, rd, (double)n * R, theta);
        }
    }
    float *att = q4_alloc((size_t)S * H * D * 4);
    float *flip_gap = q4_alloc((size_t)S * sizeof(float));
    for (int t = 0; t < S; t++) flip_gap[t] = NAN;
    const float scale = 1.f / sqrtf((float)D), iscale = 1.f / sqrtf((float)ID);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const int p = pos0 + (int)t;
        const int nc = (p + 1) / R;  // complete blocks visible to this query
        int *pos = malloc((size_t)(p + 1) * sizeof(int));
        int np = 0;
        if (nc <= KB) {
            for (int j = 0; j <= p; j++) pos[np++] = j;
            if (sel_dump) {
                int *sd = sel_dump + t * KB;
                for (int i = 0; i < KB; i++) sd[i] = i < nc ? i : -1;
                qsort(sd, KB, sizeof(int), q4_int_cmp);
            }
        } else {
            float iq[IH][ID];
            for (int h = 0; h < IH; h++) {
                q4_rmsnorm(iqk + t * (IH + 1) * ID + h * ID, L->iq_norm, ID, c->eps, iq[h]);
                q4_rope(iq[h], rd, p, theta);
            }
            Q4Score *sc = malloc((size_t)nc * sizeof(Q4Score));
            for (int n = 0; n < nc; n++) {
                const float *bk = qs->bk + (size_t)n * ID;
                float s = 0;
                for (int h = 0; h < IH; h++) {
                    float dot = 0;
                    for (int j = 0; j < ID; j++) dot += iq[h][j] * bk[j];
                    s += dot > 0 ? dot : 0;
                }
                sc[n].s = s * iscale;
                sc[n].n = n;
            }
            qsort(sc, nc, sizeof(Q4Score), q4_score_cmp);
            int *blk = malloc(KB * sizeof(int));
            for (int i = 0; i < KB; i++) blk[i] = sc[i].n;
            qsort(blk, KB, sizeof(int), q4_int_cmp);
            if (sel_dump) memcpy(sel_dump + t * KB, blk, KB * sizeof(int));
            const int *f = q4_force_qsa[l] && p < q4_force_qsa_n ? q4_force_qsa[l] + (size_t)p * KB : NULL;
            if (f && memcmp(f, blk, KB * sizeof(int))) {
                float *byn = malloc((size_t)nc * sizeof(float));
                for (int i = 0; i < nc; i++) byn[sc[i].n] = sc[i].s;
                float lowest = INFINITY;
                for (int i = 0; i < KB; i++) {
                    if (f[i] < 0 || f[i] >= nc) q4_die("forced QSA block %d at layer %d pos %d is not eligible", f[i], l, p);
                    lowest = fminf(lowest, byn[f[i]]);
                }
                flip_gap[t] = sc[KB - 1].s - lowest;
                memcpy(blk, f, KB * sizeof(int));
                free(byn);
            }
            for (int i = 0; i < KB; i++)
                for (int r = 0; r < R; r++) pos[np++] = blk[i] * R + r;
            for (int j = nc * R; j <= p; j++) pos[np++] = j;  // the query's own partial block
            free(sc), free(blk);
        }
        float *w = malloc((size_t)np * sizeof(float));
        for (int h = 0; h < H; h++) {
            float q[D];
            q4_rmsnorm(qf + t * 2 * H * D + (size_t)h * 2 * D, L->q_norm, D, c->eps, q);
            q4_rope(q, rd, p, theta);
            const float *gate = qf + t * 2 * H * D + (size_t)h * 2 * D + D;
            const int g = h / (H / KV);
            float mx = -INFINITY;
            for (int i = 0; i < np; i++) {
                float s;
                vDSP_dotpr(q, 1, qs->k + (size_t)pos[i] * KV * D + g * D, 1, &s, D);
                w[i] = s * scale;
                if (w[i] > mx) mx = w[i];
            }
            double den = 0;
            for (int i = 0; i < np; i++) den += (w[i] = expf(w[i] - mx));
            float o[D];
            memset(o, 0, sizeof o);
            for (int i = 0; i < np; i++) {
                const float pw = (float)(w[i] / den);
                vDSP_vsma(qs->v + (size_t)pos[i] * KV * D + g * D, 1, &pw, o, 1, o, 1, D);
            }
            float *dst = att + t * H * D + (size_t)h * D;
            for (int j = 0; j < D; j++) dst[j] = o[j] * q4_sigmoid(gate[j]);
        }
        free(w), free(pos);
    });
    for (int t = 0; t < S; t++)
        if (!isnan(flip_gap[t])) {
            q4_qsa_flips++;
            if (flip_gap[t] > q4_qsa_max_gap) q4_qsa_max_gap = flip_gap[t];
            fprintf(stderr, "    forced QSA selection: layer %d pos %d, score gap %.3g\n", l, pos0 + t, flip_gap[t]);
        }
    free(flip_gap);
    q4_matmul(&L->o, att, S, out);
    free(qf), free(kk), free(vv), free(iqk), free(att);
}

// ---------------------------------------------------------------------------------------------
// MoE: router, routed experts (pread from the safetensors shards), shared expert

static int q4_verify_reads = 0;

static void q4_pread_all(int fd, void *dst, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (uint8_t *)dst + done, n - done, off + done);
        if (r <= 0) q4_die("pread of %zu bytes at %llu failed (got %zd)", n, (unsigned long long)off, r);
        done += r;
    }
}

// Read expert e of layer l: gate, up, down (weight, scales, biases each) into buf; fill QT views.
static void q4_read_expert(Q4Model *m, int l, int e, uint8_t *buf, QT out[3]) {
    Q4Layer *L = &m->L[l];
    uint8_t *p = buf;
    for (int i = 0; i < 3; i++) {
        const Q4ExpertProj *x = &L->ex[i];
        const int fd = m->st.fd[x->file];
        uint8_t *w = p, *s = p + x->w_stride, *b = s + x->s_stride;
        q4_pread_all(fd, w, x->w_stride, x->w_off + (uint64_t)e * x->w_stride);
        q4_pread_all(fd, s, x->s_stride, x->s_off + (uint64_t)e * x->s_stride);
        q4_pread_all(fd, b, x->b_stride, x->b_off + (uint64_t)e * x->b_stride);
        if (q4_verify_reads && m->st.map[x->file]) {  // the same bytes through the mapping
            const uint8_t *map = m->st.map[x->file];
            if (memcmp(w, map + x->w_off + (uint64_t)e * x->w_stride, x->w_stride) ||
                memcmp(s, map + x->s_off + (uint64_t)e * x->s_stride, x->s_stride) ||
                memcmp(b, map + x->b_off + (uint64_t)e * x->b_stride, x->b_stride))
                q4_die("expert read mismatch: layer %d expert %d part %d", l, e, i);
        }
        out[i] = q4_qt_from((const uint32_t *)w, (const uint16_t *)s, (const uint16_t *)b, x->out, x->packed,
                            x->ngroups, m->c.group_size);
        p = b + x->b_stride;
    }
}

static uint64_t q4_bytes_read = 0;

// Forced routing (parity bisection): use another implementation's expert choice, [n][layers][topk],
// with this engine's own logits for the weights. Separates router near-ties from engine bugs.
static const int *q4_force_router = NULL;
static int q4_force_n = 0;
static int q4_forced_flips = 0;
static double q4_forced_max_gap = 0, q4_forced_max_rel = 0;

static void q4_moe(Q4Model *m, int l, int pos0, const float *x, int S, float *out, int *router_dump) {
    const Q4Config *c = &m->c;
    Q4Layer *L = &m->L[l];
    const int d = c->hidden, E = c->n_experts, TK = c->topk, MI = c->moe_inter;
    float *logits = q4_alloc((size_t)S * E * 4);
    q4_matmul_f32(L->router, E, d, x, S, logits);
    int *ids = q4_alloc((size_t)S * TK * sizeof(int));
    float *wt = q4_alloc((size_t)S * TK * 4);
    int *count = q4_alloc(E * sizeof(int));
    for (int t = 0; t < S; t++) {
        Q4Score sc[E];
        for (int e = 0; e < E; e++) sc[e] = (Q4Score){logits[(size_t)t * E + e], e};
        qsort(sc, E, sizeof(Q4Score), q4_score_cmp);
        if (q4_force_router && pos0 + t < q4_force_n) {
            const int *f = q4_force_router + ((size_t)(pos0 + t) * c->n_layers + l) * TK;
            int same = 1;
            for (int k = 0; k < TK && same; k++) {
                int found = 0;
                for (int j = 0; j < TK; j++) found |= sc[j].n == f[k];
                same = found;
            }
            if (!same) {  // the gap between our k-th logit and the lowest forced logit
                float lowest = INFINITY;
                for (int k = 0; k < TK; k++) lowest = fminf(lowest, logits[(size_t)t * E + f[k]]);
                const double gap = sc[TK - 1].s - lowest, rel = gap / fmax(fabs(sc[TK - 1].s), 1e-6);
                q4_forced_flips++;
                if (gap > q4_forced_max_gap) q4_forced_max_gap = gap;
                if (rel > q4_forced_max_rel) q4_forced_max_rel = rel;
                fprintf(stderr, "    forced routing: layer %d pos %d, logit gap %.3g (rel %.3g)\n", l, pos0 + t, gap, rel);
            }
            for (int k = 0; k < TK; k++) sc[k] = (Q4Score){logits[(size_t)t * E + f[k]], f[k]};
            qsort(sc, TK, sizeof(Q4Score), q4_score_cmp);
        }
        float mx = sc[0].s, den = 0;
        for (int k = 0; k < TK; k++) den += expf(sc[k].s - mx);
        for (int k = 0; k < TK; k++) {
            ids[t * TK + k] = sc[k].n;
            wt[t * TK + k] = expf(sc[k].s - mx) / den;
            count[sc[k].n]++;
        }
        if (router_dump) memcpy(router_dump + (size_t)t * c->n_layers * TK + l * TK, ids + t * TK, TK * sizeof(int));
    }
    // Per (token, slot) expert outputs, summed in slot order afterwards.
    float *eo = q4_alloc((size_t)S * TK * d * 4);
    uint8_t *buf = malloc(L->expert_bytes);
    for (int e = 0; e < E; e++) {
        if (!count[e]) continue;
        QT P[3];
        q4_read_expert(m, l, e, buf, P);
        q4_bytes_read += L->expert_bytes;
        const int n = count[e];
        int *slot = malloc(n * sizeof(int));
        float *xe = malloc((size_t)n * d * 4), *gt = malloc((size_t)n * MI * 4), *up = malloc((size_t)n * MI * 4);
        float *dn = malloc((size_t)n * d * 4);
        int j = 0;
        for (int t = 0; t < S; t++)
            for (int k = 0; k < TK; k++)
                if (ids[t * TK + k] == e) {
                    slot[j] = t * TK + k;
                    memcpy(xe + (size_t)j * d, x + (size_t)t * d, d * 4);
                    j++;
                }
        q4_matmul(&P[0], xe, n, gt);
        q4_matmul(&P[1], xe, n, up);
        for (size_t i = 0; i < (size_t)n * MI; i++) gt[i] = q4_silu(gt[i]) * up[i];
        q4_matmul(&P[2], gt, n, dn);
        for (int i = 0; i < n; i++) memcpy(eo + (size_t)slot[i] * d, dn + (size_t)i * d, d * 4);
        free(slot), free(xe), free(gt), free(up), free(dn);
    }
    free(buf);
    float *sg = q4_alloc((size_t)S * 4), *sh_g = q4_alloc((size_t)S * c->shared_inter * 4);
    float *sh_u = q4_alloc((size_t)S * c->shared_inter * 4), *sh = q4_alloc((size_t)S * d * 4);
    q4_matmul(&L->sh_gate_score, x, S, sg);
    q4_matmul(&L->sh_gate, x, S, sh_g);
    q4_matmul(&L->sh_up, x, S, sh_u);
    for (size_t i = 0; i < (size_t)S * c->shared_inter; i++) sh_g[i] = q4_silu(sh_g[i]) * sh_u[i];
    q4_matmul(&L->sh_down, sh_g, S, sh);
    for (size_t t = 0; t < (size_t)S; t++) {
        const float gate = q4_sigmoid(sg[t]);
        for (int j = 0; j < d; j++) {
            float acc = 0;
            for (int k = 0; k < TK; k++) acc += eo[(t * TK + k) * d + j] * wt[t * TK + k];
            out[t * d + j] = acc + gate * sh[t * d + j];
        }
    }
    free(logits), free(ids), free(wt), free(count), free(eo), free(sg), free(sh_g), free(sh_u), free(sh);
}

// ---------------------------------------------------------------------------------------------
// Engram (per-layer n-gram embedding)

static void q4_engram_rows(Q4Model *m, Q4State *s, const int *ids, int S, int64_t *rows) {
    const Q4Config *c = &m->c;
    Q4Engram *E = &m->ple;
    const int hpn = c->heads_per_ngram, eos = c->eos;
    for (int t = 0; t < S; t++) {
        const int64_t t0 = ids[t];
        const int64_t t1 = t >= 1 ? ids[t - 1] : s->ple_prev[1];
        const int64_t older = t >= 2 ? ids[t - 2] : (t == 1 ? s->ple_prev[1] : s->ple_prev[0]);
        const int64_t t2 = t1 == eos ? eos : older;  // a token older than an EOS reads as EOS
        uint64_t mixed = (uint64_t)t0 * E->mult[0];
        mixed ^= (uint64_t)t1 * E->mult[1];
        for (int h = 0; h < hpn; h++) rows[(size_t)t * E->n_heads + h] = (int64_t)(mixed % (uint64_t)E->sizes[h]);
        mixed ^= (uint64_t)t2 * E->mult[2];
        for (int h = hpn; h < 2 * hpn; h++) rows[(size_t)t * E->n_heads + h] = (int64_t)(mixed % (uint64_t)E->sizes[h]);
    }
}

// Token history for the next chunk: the last two tokens as they are (not EOS-substituted).
static void q4_engram_advance(Q4State *s, const int *ids, int S) {
    if (S >= 2) {
        s->ple_prev[0] = ids[S - 2];
        s->ple_prev[1] = ids[S - 1];
    } else {
        s->ple_prev[0] = s->ple_prev[1];
        s->ple_prev[1] = ids[0];
    }
}

static void q4_engram(Q4Model *m, Q4State *s, const int *ids, int S, const float *h, float *ple_out, int64_t *rows_dump) {
    const Q4Config *c = &m->c;
    Q4Engram *E = &m->ple;
    const int d = c->hidden, hc = c->hc, hcd = hc * d, nh = E->n_heads, hd = E->head_dim, gs = c->group_size;
    int64_t *rows = q4_alloc((size_t)S * nh * sizeof(int64_t));
    q4_engram_rows(m, s, ids, S, rows);
    if (rows_dump) memcpy(rows_dump, rows, (size_t)S * nh * sizeof(int64_t));
    // Gather and dequantize the 16 rows per token (pread: the tables never become resident).
    float *emb = q4_alloc((size_t)S * c->ple_dim * 4);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int h = 0; h < nh; h++) {
            const int64_t r = rows[t * nh + h];
            const int wb = E->packed * 4, sb = E->ngroups * 2;
            uint8_t w[512];
            uint16_t sc[16], bi[16];
            int file;
            uint64_t wo, so, bo;
            q4_engram_loc(E, h, r, &file, &wo, &so, &bo);
            const int fd = m->st.fd[file];
            q4_pread_all(fd, w, wb, wo);
            q4_pread_all(fd, sc, sb, so);
            q4_pread_all(fd, bi, sb, bo);
            QT q = q4_qt_from((const uint32_t *)w, sc, bi, 1, E->packed, E->ngroups, gs);
            q4_deq_row(&q, 0, emb + t * c->ple_dim + h * hd);
        }
    });
    float *key = q4_alloc((size_t)S * hcd * 4), *val = q4_alloc((size_t)S * d * 4);
    float *qry = q4_alloc((size_t)S * hcd * 4), *gated = q4_alloc((size_t)S * hcd * 4);
    float *nc = q4_alloc((size_t)S * hcd * 4);
    q4_matmul(&E->key_proj, emb, S, key);
    q4_matmul(&E->value_proj, emb, S, val);
    const float isd = 1.f / sqrtf((float)d);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int st = 0; st < hc; st++) {
            float *k = key + t * hcd + st * d, *q = qry + t * hcd + st * d;
            q4_rmsnorm(k, E->norm_key + st * d, d, c->eps, k);
            q4_rmsnorm(h + t * hcd + st * d, E->norm_query + st * d, d, c->eps, q);
            float g = 0;
            for (int j = 0; j < d; j++) g += k[j] * q[j];
            g *= isd;
            g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (float)((g > 0) - (g < 0));
            const float sg = q4_sigmoid(g);
            float *o = gated + t * hcd + st * d;
            for (int j = 0; j < d; j++) o[j] = sg * val[t * d + j];
            q4_rmsnorm(o, E->norm_conv + st * d, d, c->eps, nc + t * hcd + st * d);
        }
    });
    // Depthwise conv, kernel k, dilation ngram_size, over [state; norm_conv(gated)], then SiLU.
    const int K = c->ple_conv_k, dil = c->ngram, sl = (K - 1) * dil;
    float *win = q4_alloc((size_t)(sl + S) * hcd * 4);
    memcpy(win, s->ple_conv, (size_t)sl * hcd * 4);
    memcpy(win + (size_t)sl * hcd, nc, (size_t)S * hcd * 4);
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int ch = 0; ch < hcd; ch++) {
            float acc = 0;
            for (int k = 0; k < K; k++) acc += E->conv_w[ch * K + k] * win[(t + (size_t)k * dil) * hcd + ch];
            ple_out[t * hcd + ch] = gated[t * hcd + ch] + q4_silu(acc);
        }
    });
    memcpy(s->ple_conv, win + (size_t)S * hcd, (size_t)sl * hcd * 4);
    q4_engram_advance(s, ids, S);
    free(rows), free(emb), free(key), free(val), free(qry), free(gated), free(nc), free(win);
}

// ---------------------------------------------------------------------------------------------
// lm_head: top-k logits and log-sum-exp per position, without materialising [S][vocab]

static void q4_lm_head_topk(Q4Model *m, const float *x, int S, int TOPK, int *top_ids, float *top_vals, float *lse) {
    const QT *t = &m->lm_head;
    const int in = t->in, V = t->out, CH = 16384;
    float *W = malloc((size_t)CH * in * 4), *lg = malloc((size_t)S * CH * 4);
    double *mx = malloc(S * sizeof(double)), *sum = malloc(S * sizeof(double));
    if (!W || !lg || !mx || !sum) q4_die("out of memory in lm_head");
    for (int s = 0; s < S; s++) {
        mx[s] = -INFINITY, sum[s] = 0;
        for (int k = 0; k < TOPK; k++) top_vals[s * TOPK + k] = -INFINITY, top_ids[s * TOPK + k] = -1;
    }
    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int r0 = 0; r0 < V; r0 += CH) {
        const int n = V - r0 < CH ? V - r0 : CH;
        dispatch_apply(n, gq, ^(size_t i) { q4_deq_row(t, r0 + (int)i, W + i * in); });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, S, n, in, 1.f, x, in, W, in, 0.f, lg, n);
        dispatch_apply(S, gq, ^(size_t s) {
            const float *row = lg + s * n;
            float *tv = top_vals + s * TOPK;
            int *ti = top_ids + s * TOPK;
            double m0 = mx[s];
            for (int i = 0; i < n; i++) if (row[i] > m0) m0 = row[i];
            double acc = sum[s] * exp(mx[s] - m0);
            for (int i = 0; i < n; i++) {
                acc += exp((double)row[i] - m0);
                if (row[i] > tv[TOPK - 1]) {  // insert into the sorted top list
                    int k = TOPK - 1;
                    while (k > 0 && tv[k - 1] < row[i]) tv[k] = tv[k - 1], ti[k] = ti[k - 1], k--;
                    tv[k] = row[i], ti[k] = r0 + i;
                }
            }
            mx[s] = m0, sum[s] = acc;
        });
    }
    for (int s = 0; s < S; s++) lse[s] = (float)(mx[s] + log(sum[s]));
    free(W), free(lg), free(mx), free(sum);
}

// ---------------------------------------------------------------------------------------------
// Forward: one chunk of S tokens at positions s->pos .. s->pos + S - 1, layer by layer.

static void q4_forward(Q4Model *m, Q4State *s, const int *ids, int S, Q4Dump *D, int TOPK, int *top_ids,
                       float *top_vals, float *lse) {
    const Q4Config *c = &m->c;
    const int d = c->hidden, hc = c->hc, hcd = hc * d, pos0 = s->pos;
    float *h = q4_alloc((size_t)S * hcd * 4), *x = q4_alloc((size_t)S * d * 4);
    float *y = q4_alloc((size_t)S * d * 4), *inj = q4_alloc((size_t)S * hc * 4);
    char nm[64];
    for (int t = 0; t < S; t++) {
        if (ids[t] < 0 || ids[t] >= c->vocab) q4_die("token id %d out of range", ids[t]);
        q4_deq_row(&m->embed, ids[t], x + (size_t)t * d);
    }
    q4_dump_rows(D, "emb", x, S, d, pos0);
    for (int t = 0; t < S; t++)
        for (int st = 0; st < hc; st++) memcpy(h + (size_t)t * hcd + st * d, x + (size_t)t * d, d * 4);
    for (int l = 0; l < c->n_layers; l++) {
#define DUMP(sfx, arr, dim) snprintf(nm, sizeof nm, "L%d." sfx, l), q4_dump_rows(D, nm, arr, S, dim, pos0)
        DUMP("h_in", h, hcd);
        if (l == c->ple_layer) {
            float *po = q4_alloc((size_t)S * hcd * 4);
            q4_engram(m, s, ids, S, h, po, D && D->engram ? D->engram + (size_t)pos0 * m->ple.n_heads : NULL);
            DUMP("ple", po, hcd);
            for (size_t i = 0; i < (size_t)S * hcd; i++) h[i] += po[i];
            free(po);
        }
        q4_hc(m, &m->L[l].hc_attn, h, S, x, inj);
        DUMP("attn_x", x, d);
        DUMP("attn_inject", inj, hc);
        if (c->is_attn[l])
            q4_qsa(m, l, &s->qsa[l], pos0, x, S, y, D && D->qsa[l] ? D->qsa[l] + (size_t)pos0 * (c->idx_budget / c->idx_ratio) : NULL);
        else
            q4_gdn(m, l, &s->gdn[l], x, S, y);
        DUMP("attn_out", y, d);
        q4_inject(c, h, y, inj, S);
        q4_hc(m, &m->L[l].hc_mlp, h, S, x, inj);
        DUMP("mlp_x", x, d);
        DUMP("mlp_inject", inj, hc);
        q4_moe(m, l, pos0, x, S, y, D && D->router ? D->router + (size_t)pos0 * c->n_layers * c->topk : NULL);
        DUMP("moe_out", y, d);
        q4_inject(c, h, y, inj, S);
        DUMP("h_out", h, hcd);
#undef DUMP
    }
    q4_hc(m, &m->mixer, h, S, x, NULL);
    q4_dump_rows(D, "final", x, S, d, pos0);
    if (top_ids) q4_lm_head_topk(m, x, S, TOPK, top_ids, top_vals, lse);
    s->pos += S;
    free(h), free(x), free(y), free(inj);
}
