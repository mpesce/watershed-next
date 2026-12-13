// qwen4_gpu.h — Qwen4-35B-A3B forward pass on Metal, a chunk of S tokens at a time (S = 1 to decode).
//
// Reuses the CPU reference's loader (qwen4_ref.h). Dense tensors are no-copy Metal buffers over the
// page-aligned ranges of the mmapped safetensors shards they occupy (no extracted copy on disk).
// The chunk goes through the model layer by layer. Per layer: one command buffer for the gated
// residual, the token mixer (Gated DeltaNet or QSA) and the router logits; then the CPU picks the
// top-8 experts per token and preads every expert the chunk uses, once, into a staging buffer; the
// next command buffer runs the experts, the shared expert and the combine, followed by the next
// layer's first half. Engram rows are pread and dequantised on the CPU. Kernels: qwen4_kernels.metal
// (float32 accumulation).
#pragma once
#import <Metal/Metal.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/param.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

static double q4_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static NSMutableArray *q4g_keep;  // owns every Metal object; structs hold unretained references

typedef struct {
    __unsafe_unretained id<MTLBuffer> b;
    NSUInteger off;
} Q4GB;

typedef struct {
    Q4GB w, s, b;
    int out, in, bits;
} Q4GQ;

typedef struct {
    Q4GQ down, up, inj;  // inj: the inject rows, when stored apart (split)
    Q4GB norm;
    int combine, split;
} Q4GH;

typedef struct {
    Q4GQ qkv, z, a, b, out_proj;
    Q4GB conv_w, A_log, dt_bias, gnorm;
    Q4GQ q, k, v, o, idx;
    Q4GB q_norm, k_norm, iq_norm, ik_norm;
    Q4GB router;
    Q4GQ sh_gate, sh_up, sh_down, sh_gs;
    Q4GH hca, hcm;
    __unsafe_unretained id<MTLBuffer> conv_state, ssm, kc, vc, raw, bk;
} Q4GL;

typedef struct {
    uint32_t out_dim, in_dim, n_tok, x_stride, y_stride, w_stride, sb_stride, in_div, segmented;
} Q4GMMArgs;
typedef struct {
    uint32_t D, in_stride, out_stride, w_mod;
    float eps;
} Q4GNormArgs;
typedef struct {
    uint32_t D, in_stride, out_stride, rd, in_tok, out_tok, pos0, _pad;
    float eps;
} Q4GRopeArgs;
typedef struct {
    uint32_t H, KV, D, R, KB, pos0, IH, ID, sc_stride;
    float scale;
} Q4GQsaArgs;

#define Q4G_LOGIT_ROWS 16
#define Q4G_QSA_PARTS 8  // = QSA_PARTS in qwen4_kernels.metal

typedef struct {
    Q4Model *m;
    __unsafe_unretained id<MTLDevice> dev;
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLComputePipelineState> p_mm[9][2], p_mg[9][3], p_mmf32, p_norm, p_premix, p_mix, p_inject, p_copy,
        p_conv, p_qknorm, p_gates, p_scan, p_outnorm, p_rope, p_blockkey, p_scores, p_topk, p_attn, p_attn_g, p_attn_part, p_attn_merge, p_keep_warm, p_swiglu,
        p_combine, p_plegate, p_pleconv, p_rope_h, p_copy_h, p_attn_h, p_attn_g_h, p_attn_part_h;
    Q4GL L[Q4_MAX_LAYERS];
    Q4GQ lm_head;
    Q4GH mixer;
    Q4GQ ple_key, ple_val;
    Q4GB ple_nk, ple_nq, ple_nc, ple_cw;
    // activations, [smax][...]
    __unsafe_unretained id<MTLBuffer> h, hin, n, dn, t, wup, xa, ia, ya, xm, im, ym;
    __unsafe_unretained id<MTLBuffer> qkv, z, av, bv, cout, gg, beta, yv;
    __unsafe_unretained id<MTLBuffer> qraw, kraw, vraw, iqraw, qr, iq, att, scores, selb, fsel, rope, attp;
    __unsafe_unretained id<MTLBuffer> rl, wts, eo, g8, u8, act, shg, shu, sha, sh, sgt, seg, idx, staging;
    __unsafe_unretained id<MTLBuffer> pemb, pkey, pval, pgated, pnc, pout, pstate;
    __unsafe_unretained id<MTLBuffer> xf, logits, ind;
    __unsafe_unretained id<MTLSharedEvent> ev;  // GPU <-> CPU hand-off at each layer's routing
    int profile;                       // one command buffer per component, GPU time per component
    int kv_half;                       // K / V caches in float16 (q4g_kv_half at init)
    double prof_t[16];
    long prof_n[16];
    uint64_t evv;
    size_t slot;            // bytes per expert slot in staging
    int nslots;
    uint64_t ex_off[3][3];  // offset within a slot of [proj][w, s, b]
    Q4State cpu;            // engram token history
    int pos, cap, smax, sc_stride;
    int64_t *rows;          // engram rows of the chunk
    int *ids_tk;            // [smax][topk] experts per token, this layer
    double t_gpu, t_io, t_cpu, t_busy;  // seconds: CPU waiting for the GPU, expert reads, other CPU, GPU command buffer span
    long n_cb;
    uint64_t io_bytes;
    int mmap_reads;                   // copy resident expert pages from the mapping instead of pread
    int gemm;                         // prefill matrix products with the simdgroup-matrix GEMM (mm_g)
    int attn_grouped;                 // QSA attention per KV head (qsa_attn_g) instead of per query head
    int ex_tt;                        // tokens per expert GEMM tile in this chunk
    int dense_tt, ex_tt_force;        // tile-size overrides for tuning (env Q4G_DENSE_TT, Q4G_EX_TT); 0 = automatic
    volatile int keep_warm_on;        // keep-warm loop running (q4g_keep_warm)
    uint64_t io_hit, io_miss;         // bytes copied from resident pages / read with pread
    uint64_t lat_hist[24];            // per-expert read latency, bucket i: [2^i, 2^(i+1)) microseconds
    // Expert pool (pool_n > 0): staging holds pool_n experts across tokens. An expert already there is
    // used in place; a miss takes the least recently used slot that this layer does not need. Decode
    // moves what it uses to the front; prefill leaves the order alone, so a long prompt cycles through
    // the slots at the back instead of flushing the experts decode keeps using.
    int pool_n, pool_head, pool_tail;
    unsigned pool_stamp, *pool_pin;
    int *pool_slot, *pool_ex, *pool_prev, *pool_next;
    int fd_x[Q4_MAX_FILES];           // descriptors for expert reads (F_NOCACHE with the pool on iOS; kept open
                                      // for the engine's lifetime, which is the process's)
    uint64_t pool_hit_bytes;          // expert bytes used in place from the pool
    // Expert reads run on other threads, which must not q4_die (a longjmp onto another thread's stack):
    // they record the first failure here and the caller dies after the reads.
    int io_err;
    char io_err_msg[256];
    void *cb_live;                    // the chunk's command buffer while it can wait on a hand-off (retained)
    // Measurement only (env Q4G_PREDICT_OUT): layer l+1's router applied to layer l's MoE input; the
    // top Q4G_PRED_N per token and layer go to the file, int32 [S][layers][Q4G_PRED_N] (layer 0: -1).
    FILE *pred_f;
    __unsafe_unretained id<MTLBuffer> rlp;
    int *pred;                        // [smax][layers][Q4G_PRED_N] for the current chunk
} Q4GPU;
#define Q4G_PRED_N 16

static size_t q4g_page;

// Expert pool and read options, set before q4g_init; the environment (Q4G_POOL_MB, Q4G_POOL_NOCACHE,
// Q4G_IO_THREADS) overrides them.
static int q4g_pool_mb = 0;       // > 0: keep this many MB of experts across tokens (Q4GPU.pool_n)
// With the pool, how expert misses are read. iOS: with F_NOCACHE, since the page cache gets little room
// there and would only hold a second copy. macOS: through the page cache, which can hold much of the model
// and serves most misses (M4 Air, 24 GB, 1.5 GB pool: 13.9 tok/s, against 12.5 without the pool).
#if TARGET_OS_IPHONE
static int q4g_pool_nocache = 1;
#else
static int q4g_pool_nocache = 0;
#endif
static int q4g_io_threads = 0;    // > 0: expert reads on this many dedicated threads; 0: dispatch_apply
static int q4g_kv_half = 0;       // QSA K / V caches in float16 (half the memory); env Q4G_KV_HALF
static long q4g_fail_read = 0;    // test hook (env Q4G_FAIL_READ=N): the Nth expert read from now fails
static int q4g_snapshots = 0;     // state snapshots the caller allocates after init (prompt cache);
                                  // the automatic pool budgets for them

// Expert reads on q4g_io_threads dedicated threads. Each blocks in pread, so the thread count is the
// number of reads in flight; dispatch_apply runs about one per CPU core.
static pthread_mutex_t q4io_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q4io_cv = PTHREAD_COND_INITIALIZER, q4io_done = PTHREAD_COND_INITIALIZER;
static void (^q4io_job)(size_t);
static size_t q4io_n;
static _Atomic size_t q4io_next;
static uint64_t q4io_gen;
static int q4io_nthreads, q4io_finished;

static void *q4io_worker(void *arg) {
    (void)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&q4io_mu);
        while (q4io_gen == seen) pthread_cond_wait(&q4io_cv, &q4io_mu);
        seen = q4io_gen;
        void (^job)(size_t) = q4io_job;
        const size_t n = q4io_n;
        pthread_mutex_unlock(&q4io_mu);
        for (size_t i; (i = atomic_fetch_add(&q4io_next, 1)) < n;) job(i);
        pthread_mutex_lock(&q4io_mu);
        if (++q4io_finished == q4io_nthreads) pthread_cond_signal(&q4io_done);
        pthread_mutex_unlock(&q4io_mu);
    }
    return NULL;
}

static void q4g_par(size_t n, void (^job)(size_t)) {
    if (q4g_io_threads <= 0 || n < 2) {
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), job);
        return;
    }
    if (!q4io_nthreads) {
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_set_qos_class_np(&at, QOS_CLASS_USER_INITIATED, 0);
        int started = 0;
        for (; started < q4g_io_threads; started++) {
            pthread_t th;
            if (pthread_create(&th, &at, q4io_worker, NULL)) break;
            pthread_detach(th);
        }
        pthread_attr_destroy(&at);
        if (started < q4g_io_threads) fprintf(stderr, "qwen4: started %d of %d I/O threads\n", started, q4g_io_threads);
        if (!started) {  // none: fall back to dispatch_apply from now on
            q4g_io_threads = 0;
            dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), job);
            return;
        }
        q4io_nthreads = started;  // the workers count themselves against this
    }
    pthread_mutex_lock(&q4io_mu);
    q4io_job = job, q4io_n = n, q4io_finished = 0;
    atomic_store(&q4io_next, 0);
    q4io_gen++;
    pthread_cond_broadcast(&q4io_cv);
    while (q4io_finished < q4io_nthreads) pthread_cond_wait(&q4io_done, &q4io_mu);
    q4io_job = nil;
    pthread_mutex_unlock(&q4io_mu);
}

static id q4g_hold(id o, const char *what) {
    if (!o) q4_die("Metal allocation failed: %s", what);
    [q4g_keep addObject:o];
    return o;
}

// A no-copy buffer over the pages of the shard mapping that hold [p, p + n).
static Q4GB q4g_wrap(Q4GPU *g, const void *p, size_t n) {
    Q4Store *st = &g->m->st;
    for (int f = 0; f < st->nreg; f++) {
        const uint8_t *base = st->reg[f].base;
        if ((const uint8_t *)p >= base && (const uint8_t *)p + n <= base + st->reg[f].len) {
            const size_t off = (const uint8_t *)p - base;
            const size_t start = off & ~(q4g_page - 1);
            const size_t end = (off + n + q4g_page - 1) & ~(q4g_page - 1);
            id<MTLBuffer> b = q4g_hold([g->dev newBufferWithBytesNoCopy:(void *)(base + start) length:end - start
                                                               options:MTLResourceStorageModeShared deallocator:nil],
                                       "weight view");
            return (Q4GB){b, off - start};
        }
    }
    q4_die("tensor pointer outside the shard mappings");
}

static Q4GQ q4g_qt(Q4GPU *g, const QT *q) {
    const size_t wbytes = (size_t)q->out * q->in * q->bits / 8, sbytes = (size_t)q->out * (q->in / q->gs) * 2;
    return (Q4GQ){q4g_wrap(g, q->w, wbytes), q4g_wrap(g, q->s, sbytes), q4g_wrap(g, q->b, sbytes), q->out, q->in, q->bits};
}

static size_t q4g_buf_total;  // bytes allocated by q4g_buf since q4g_init began, to check q4g_plan_bytes

static id<MTLBuffer> q4g_buf(Q4GPU *g, size_t bytes) {
    id<MTLBuffer> b = q4g_hold([g->dev newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared], "buffer");
    memset(b.contents, 0, b.length);
    q4g_buf_total += bytes ? bytes : 16;
    return b;
}

static Q4GB q4g_copy(Q4GPU *g, const float *p, size_t n) {
    id<MTLBuffer> b = q4g_hold([g->dev newBufferWithBytes:p length:n * 4 options:MTLResourceStorageModeShared], "weights");
    return (Q4GB){b, 0};
}

static Q4GH q4g_hc(Q4GPU *g, const Q4HC *h) {
    const Q4Config *c = &g->m->c;
    return (Q4GH){q4g_qt(g, &h->down), q4g_qt(g, &h->up), h->split ? q4g_qt(g, &h->inj) : (Q4GQ){0},
                  q4g_copy(g, h->norm_w, (size_t)c->hc * c->hidden), h->combine, h->split};
}

static id<MTLComputePipelineState> q4g_pipe(Q4GPU *g, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) q4_die("kernel %s not found", name.UTF8String);
    NSError *err = nil;
    id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) q4_die("pipeline %s: %s", name.UTF8String, err.localizedDescription.UTF8String);
    return q4g_hold(p, name.UTF8String);
}

// The Metal buffers q4g_init allocates for a context of cap positions and chunks of up to smax tokens, in
// bytes: the attention and index caches, the recurrent state and the activations. Expert staging (or the
// pool) is not included. *grows (if not NULL) gets the part that grows with the context, *state the
// recurrent state a prompt-cache snapshot copies. Keep in step with q4g_init, which checks it at load.
static size_t q4g_plan_bytes(const Q4Config *c, int cap, int smax, int kv_half, size_t *grows, size_t *state) {
    const size_t S = smax, d = c->hidden, hcd = (size_t)c->hc * d, kd = (size_t)c->lin_nk * c->lin_dk;
    const size_t vd = (size_t)c->lin_nv * c->lin_dv, cd = 2 * kd + vd, kvd = (size_t)c->n_kv * c->head_dim;
    const size_t KB = c->idx_budget / c->idx_ratio, lr = c->hc_lowrank, TK = c->topk, MI = c->moe_inter;
    const size_t SI = c->shared_inter, NE = c->n_experts, nv = c->lin_nv, nh = c->n_heads, hd = c->head_dim;
    const size_t idd = c->idx_dim, sc = (size_t)cap / c->idx_ratio + 1;
    size_t ctx = 0, fixed = 0, st = 0;
#define A(sum, bytes) ((sum) += (bytes) ? (size_t)(bytes) : 16)
#define F(floats) A(fixed, (size_t)(floats) * 4)
    for (int l = 0; l < c->n_layers; l++)
        if (c->is_attn[l]) {
            A(ctx, (size_t)cap * kvd * (kv_half ? 2 : 4)), A(ctx, (size_t)cap * kvd * (kv_half ? 2 : 4));
            A(ctx, (size_t)cap * idd * 4), A(ctx, sc * idd * 4);
        } else {
            A(st, (size_t)(c->lin_conv - 1) * cd * 4), A(st, nv * c->lin_dv * c->lin_dk * 4);
        }
    F(S * hcd); F(S * hcd); F(S * (lr + c->hc)); F(S * lr); F(S * hcd);
    F(S * d); F(S * c->hc); F(S * d); F(S * d); F(S * c->hc); F(S * d);
    F(S * cd); F(S * vd); F(S * nv); F(S * nv); F(S * cd); F(S * nv); F(S * nv); F(S * vd);
    F(S * 2 * nh * hd); F(S * kvd); F(S * kvd); F(S * (c->idx_heads + 1) * idd); F(S * nh * hd);
    F(S * c->idx_heads * idd); F(S * nh * hd); F((size_t)16 * c->n_kv * Q4G_QSA_PARTS * 8 * (hd + 2));
    A(ctx, S * sc * 4); F(S * KB); F(S * KB);
    F(S * NE); F(S * TK); F(S * TK * d); F(S * TK * MI); F(S * TK * MI);
    F(S * TK * MI); F(S * SI); F(S * SI); F(S * SI); F(S * d); F(S);
    F(3 * NE); F(S * TK); F(S * c->ple_dim); F(S * d);
    A(st, (size_t)(c->ple_conv_k - 1) * c->ngram * hcd * 4);
    F(S * d); F((size_t)Q4G_LOGIT_ROWS * c->vocab); F(16);
    A(ctx, (size_t)cap * c->rotary_dim * 4);
#undef F
#undef A
    if (grows) *grows = ctx;
    if (state) *state = st;
    return ctx + fixed + st;
}

// One expert slot: gate (w, s, b), up (w, s, b), down (w, s, b), each 256-byte aligned, rounded up to whole
// pages. off (if not NULL) gets the offsets within the slot.
static size_t q4g_slot_layout(const Q4Model *m, uint64_t off[3][3]) {
    const Q4Layer *L0 = &m->L[0];
    size_t o = 0;
    for (int i = 0; i < 3; i++) {
        const uint64_t len[3] = {L0->ex[i].w_stride, L0->ex[i].s_stride, L0->ex[i].b_stride};
        for (int j = 0; j < 3; j++) {
            if (off) off[i][j] = o;
            o += (len[j] + 255) & ~255ull;
        }
    }
    const size_t page = getpagesize();
    return (o + page - 1) & ~(page - 1);
}

// The smallest expert buffer q4g_init allocates: the staging buffer without the pool, the pool's minimum
// with the automatic pool (pool_mb < 0), or the pool of pool_mb MB.
__attribute__((unused)) static size_t q4g_min_expert_bytes(const Q4Model *m, int smax, int pool_mb) {
    const Q4Config *c = &m->c;
    const size_t slot = q4g_slot_layout(m, NULL), all = (size_t)c->n_layers * c->n_experts;
    size_t n = (size_t)smax * c->topk < (size_t)c->n_experts ? (size_t)smax * c->topk : (size_t)c->n_experts;
    if (pool_mb != 0) {
        n = pool_mb > 0 ? (size_t)pool_mb * 1000000 / slot : 0;
        if (n < (size_t)c->n_experts + 64) n = c->n_experts + 64;
        if (n > all) n = all;
    }
    return n * slot;
}

// cap: context length; smax: largest chunk.
static void q4g_init(Q4GPU *g, Q4Model *m, const char *shader_path, int cap, int smax) {
    memset(g, 0, sizeof(*g));
    q4g_buf_total = 0;
    if (getenv("Q4G_KV_HALF")) q4g_kv_half = atoi(getenv("Q4G_KV_HALF"));
    g->kv_half = q4g_kv_half;
    q4g_keep = [NSMutableArray array];
    q4g_page = getpagesize();
    g->m = m;
    g->cap = cap;
    g->smax = smax;
    const Q4Config *c = &m->c;
    if (c->lin_dk != 128 || c->lin_dv % 32) q4_die("gdn_scan assumes key head dim 128 (got %d)", c->lin_dk);
    if (c->head_dim > 512 || c->idx_dim > 512) q4_die("head dims above 512 are not supported");
    if (c->idx_budget / c->idx_ratio > 2048) q4_die("QSA budget of %d blocks: the GPU top-k keeps at most 2048", c->idx_budget / c->idx_ratio);
    if (c->idx_budget + c->idx_ratio - 1 > 2304) q4_die("QSA budget too large for qsa_attn");
    id<MTLDevice> dev = q4g_hold(MTLCreateSystemDefaultDevice(), "device");
    g->dev = dev;
    g->queue = q4g_hold([dev newCommandQueue], "queue");
    g->ev = q4g_hold([dev newSharedEvent], "shared event");
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(shader_path) encoding:NSUTF8StringEncoding error:&err];
    if (!src) q4_die("cannot read %s", shader_path);
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;  // IEEE exp/rsqrt: parity with the CPU reference
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) q4_die("shader compile: %s", err.localizedDescription.UTF8String);
    const int bits_list[3] = {4, 5, 8};
    for (int i = 0; i < 3; i++) {
        g->p_mm[bits_list[i]][0] = q4g_pipe(g, lib, [NSString stringWithFormat:@"mm_q%d_t1", bits_list[i]]);
        g->p_mm[bits_list[i]][1] = q4g_pipe(g, lib, [NSString stringWithFormat:@"mm_q%d_t16", bits_list[i]]);
        g->p_mg[bits_list[i]][0] = q4g_pipe(g, lib, [NSString stringWithFormat:@"mm_g%d_t16", bits_list[i]]);
        g->p_mg[bits_list[i]][1] = q4g_pipe(g, lib, [NSString stringWithFormat:@"mm_g%d_t32", bits_list[i]]);
        g->p_mg[bits_list[i]][2] = q4g_pipe(g, lib, [NSString stringWithFormat:@"mm_g%d_t64", bits_list[i]]);
    }
#define P(field, name) g->field = q4g_pipe(g, lib, @name)
    P(p_mmf32, "mm_f32"); P(p_norm, "rms_norm_groups"); P(p_premix, "hc_premix"); P(p_mix, "hc_mix");
    P(p_inject, "hc_inject"); P(p_copy, "copy_rows"); P(p_conv, "gdn_conv"); P(p_qknorm, "gdn_qk_norm");
    P(p_gates, "gdn_gates"); P(p_scan, "gdn_scan"); P(p_outnorm, "gdn_out_norm"); P(p_rope, "norm_rope_heads");
    P(p_blockkey, "qsa_block_key"); P(p_scores, "qsa_scores"); P(p_topk, "qsa_topk"); P(p_attn, "qsa_attn"); P(p_attn_g, "qsa_attn_g"); P(p_attn_part, "qsa_attn_part");
    P(p_attn_merge, "qsa_attn_merge"); P(p_keep_warm, "keep_warm");
    P(p_rope_h, "norm_rope_heads_h"); P(p_copy_h, "copy_rows_h"); P(p_attn_h, "qsa_attn_h"); P(p_attn_g_h, "qsa_attn_g_h");
    P(p_attn_part_h, "qsa_attn_part_h");
    P(p_swiglu, "swiglu"); P(p_combine, "moe_combine"); P(p_plegate, "ple_gate"); P(p_pleconv, "ple_conv");
#undef P
    const int d = c->hidden, hcd = c->hc * d, kd = c->lin_nk * c->lin_dk, vd = c->lin_nv * c->lin_dv, cd = 2 * kd + vd;
    const int kvd = c->n_kv * c->head_dim, KB = c->idx_budget / c->idx_ratio;
    for (int l = 0; l < c->n_layers; l++) {
        Q4Layer *L = &m->L[l];
        Q4GL *G = &g->L[l];
        if (c->is_attn[l]) {
            G->q = q4g_qt(g, &L->q), G->k = q4g_qt(g, &L->k), G->v = q4g_qt(g, &L->v), G->o = q4g_qt(g, &L->o);
            G->idx = q4g_qt(g, &L->idx_qk);
            G->q_norm = q4g_copy(g, L->q_norm, c->head_dim), G->k_norm = q4g_copy(g, L->k_norm, c->head_dim);
            G->iq_norm = q4g_copy(g, L->iq_norm, c->idx_dim), G->ik_norm = q4g_copy(g, L->ik_norm, c->idx_dim);
            G->kc = q4g_buf(g, (size_t)cap * kvd * (g->kv_half ? 2 : 4)), G->vc = q4g_buf(g, (size_t)cap * kvd * (g->kv_half ? 2 : 4));
            G->raw = q4g_buf(g, (size_t)cap * c->idx_dim * 4);
            G->bk = q4g_buf(g, (size_t)(cap / c->idx_ratio + 1) * c->idx_dim * 4);
        } else {
            G->qkv = q4g_qt(g, &L->qkv), G->z = q4g_qt(g, &L->z), G->a = q4g_qt(g, &L->a), G->b = q4g_qt(g, &L->b);
            G->out_proj = q4g_qt(g, &L->out_proj);
            G->conv_w = q4g_copy(g, L->conv_w, (size_t)cd * c->lin_conv);
            G->A_log = q4g_copy(g, L->A_log, c->lin_nv), G->dt_bias = q4g_copy(g, L->dt_bias, c->lin_nv);
            G->gnorm = q4g_copy(g, L->gnorm_w, c->lin_dv);
            G->conv_state = q4g_buf(g, (size_t)(c->lin_conv - 1) * cd * 4);
            G->ssm = q4g_buf(g, (size_t)c->lin_nv * c->lin_dv * c->lin_dk * 4);
        }
        G->router = q4g_copy(g, L->router, (size_t)c->n_experts * d);
        G->sh_gate = q4g_qt(g, &L->sh_gate), G->sh_up = q4g_qt(g, &L->sh_up), G->sh_down = q4g_qt(g, &L->sh_down);
        G->sh_gs = q4g_qt(g, &L->sh_gate_score);
        G->hca = q4g_hc(g, &L->hc_attn), G->hcm = q4g_hc(g, &L->hc_mlp);
    }
    g->lm_head = q4g_qt(g, &m->lm_head);
    g->mixer = q4g_hc(g, &m->mixer);
    if (c->ple_layer >= 0) {
        Q4Engram *E = &m->ple;
        g->ple_key = q4g_qt(g, &E->key_proj), g->ple_val = q4g_qt(g, &E->value_proj);
        g->ple_nk = q4g_copy(g, E->norm_key, hcd), g->ple_nq = q4g_copy(g, E->norm_query, hcd);
        g->ple_nc = q4g_copy(g, E->norm_conv, hcd), g->ple_cw = q4g_copy(g, E->conv_w, (size_t)hcd * c->ple_conv_k);
    }
    // Activations.
    const size_t S = smax;
    const int lr = c->hc_lowrank, TK = c->topk, MI = c->moe_inter, SI = c->shared_inter;
    g->sc_stride = cap / c->idx_ratio + 1;
#define B(field, floats) g->field = q4g_buf(g, (size_t)(floats) * 4)
    B(h, S * hcd); B(n, S * hcd); B(dn, S * (lr + c->hc)); B(t, S * lr); B(wup, S * hcd);
    B(xa, S * d); B(ia, S * c->hc); B(ya, S * d); B(xm, S * d); B(im, S * c->hc); B(ym, S * d);
    B(qkv, S * cd); B(z, S * vd); B(av, S * c->lin_nv); B(bv, S * c->lin_nv); B(cout, S * cd);
    B(gg, S * c->lin_nv); B(beta, S * c->lin_nv); B(yv, S * vd);
    B(qraw, S * 2 * c->n_heads * c->head_dim); B(kraw, S * kvd); B(vraw, S * kvd);
    B(iqraw, S * (c->idx_heads + 1) * c->idx_dim); B(qr, S * c->n_heads * c->head_dim);
    B(iq, S * c->idx_heads * c->idx_dim); B(att, S * c->n_heads * c->head_dim);
    B(attp, (size_t)16 * c->n_kv * Q4G_QSA_PARTS * 8 * (c->head_dim + 2));  // split-K partials, chunks < 16
    B(scores, S * g->sc_stride); B(selb, S * KB); B(fsel, S * KB);
    B(rl, S * c->n_experts); B(wts, S * TK); B(eo, S * TK * d); B(g8, S * TK * MI); B(u8, S * TK * MI);
    B(act, S * TK * MI); B(shg, S * SI); B(shu, S * SI); B(sha, S * SI); B(sh, S * d); B(sgt, S);
    B(seg, 3 * c->n_experts); B(idx, S * TK);
    B(pemb, S * c->ple_dim); B(pval, S * d);
    // The engram's [S][hcd] scratch shares buffers that are idle while it runs (start of its layer, up to
    // that layer's hand-off): the gated residual's temporaries (n, wup; rewritten by the next hc step),
    // the routed-expert outputs (eo, written after the hand-off) and the QSA projections (qraw, used
    // only in QSA layers). pout outlives the step only for the "ple" dump at the hand-off.
    if ((size_t)2 * c->n_heads * c->head_dim < (size_t)hcd || (size_t)TK * d < (size_t)hcd) q4_die("engram scratch does not fit its aliases");
    g->pkey = g->n, g->pgated = g->wup, g->pnc = g->eo, g->pout = g->qraw;
    if (c->ple_layer >= 0 && c->is_attn[c->ple_layer]) q4_die("engram on a QSA layer: pout would share qraw");
    B(pstate, (size_t)(c->ple_conv_k - 1) * c->ngram * hcd);
    B(xf, S * d); B(logits, (size_t)Q4G_LOGIT_ROWS * c->vocab); B(ind, 16);
    // RoPE table [position][rd]: cos then sin of the rd/2 frequencies, computed as the CPU reference does.
    const int rd = c->rotary_dim, hr = rd / 2;
    B(rope, (size_t)cap * rd);
    float *rt = g->rope.contents;
    for (int p = 0; p < cap; p++)
        for (int i = 0; i < hr; i++) {
            const double a = p * pow(c->rope_theta, -2.0 * i / rd);
            rt[(size_t)p * rd + i] = (float)cos(a), rt[(size_t)p * rd + hr + i] = (float)sin(a);
        }
#undef B
    const size_t planned = q4g_plan_bytes(c, cap, smax, g->kv_half, NULL, NULL);
    if (planned != q4g_buf_total)
        fprintf(stderr, "qwen4: warning: allocated %zu bytes of buffers but q4g_plan_bytes expected %zu; "
                        "the memory check before loading is out of date\n", q4g_buf_total, planned);
    // Expert staging: one slot per expert the chunk can use.
    g->slot = q4g_slot_layout(m, g->ex_off);
    g->nslots = (int)(S * TK < (size_t)c->n_experts ? S * TK : (size_t)c->n_experts);
    if (getenv("Q4G_POOL_MB")) q4g_pool_mb = atoi(getenv("Q4G_POOL_MB"));
    if (getenv("Q4G_POOL_NOCACHE")) q4g_pool_nocache = atoi(getenv("Q4G_POOL_NOCACHE"));
    if (getenv("Q4G_IO_THREADS")) q4g_io_threads = atoi(getenv("Q4G_IO_THREADS"));
    if (getenv("Q4G_FAIL_READ")) q4g_fail_read = atol(getenv("Q4G_FAIL_READ"));
    for (int f = 0; f < m->st.nfiles; f++) g->fd_x[f] = m->st.fd[f];
    int pool_mb = q4g_pool_mb;
#if TARGET_OS_IPHONE
    if (pool_mb < 0) {  // all the memory left after loading, less -pool_mb MB of headroom
        // and less the prompt-cache snapshots the caller allocates afterwards (they fill on first use)
        size_t state = g->pstate.length;
        for (int l = 0; l < c->n_layers; l++)
            if (!c->is_attn[l]) state += g->L[l].conv_state.length + g->L[l].ssm.length;
        const long avail_mb = (long)(os_proc_available_memory() / 1000000);
        const long snap_mb = (long)((size_t)q4g_snapshots * state / 1000000);
        const long want = avail_mb + pool_mb - snap_mb;
        pool_mb = want > 0 ? (int)want : 0;
        fprintf(stderr, "qwen4: %ld MB available after loading; expert pool %d MB (%ld MB kept for snapshots)\n",
                avail_mb, pool_mb, snap_mb);
    }
#endif
    if (pool_mb > 0) {
        const int all = c->n_layers * c->n_experts;
        int n = (int)((uint64_t)pool_mb * 1000000 / g->slot);
        const int lim = (int)(dev.maxBufferLength / g->slot);  // the pool is one Metal buffer
        if (n > lim) {
            fprintf(stderr, "qwen4: expert pool capped at Metal's buffer limit, %.0f MB\n", (double)lim * g->slot / 1e6);
            n = lim;
        }
        if (n < c->n_experts + 64) {  // a prefill layer can use every expert
            n = c->n_experts + 64;
            fprintf(stderr, "qwen4: expert pool raised to its minimum, %.0f MB\n", (double)n * g->slot / 1e6);
        }
        if (n > all) n = all;
        g->pool_n = g->nslots = n;
        g->pool_slot = q4_alloc(all * sizeof(int)), g->pool_ex = q4_alloc(n * sizeof(int));
        g->pool_prev = q4_alloc(n * sizeof(int)), g->pool_next = q4_alloc(n * sizeof(int));
        g->pool_pin = q4_alloc(n * sizeof(unsigned));
        for (int x = 0; x < all; x++) g->pool_slot[x] = -1;
        for (int s = 0; s < n; s++) g->pool_ex[s] = -1, g->pool_prev[s] = s - 1, g->pool_next[s] = s + 1 < n ? s + 1 : -1, g->pool_pin[s] = 0;
        g->pool_head = 0, g->pool_tail = n - 1;
        if (q4g_pool_nocache)
            for (int f = 0; f < m->st.nfiles; f++) {
                char path[MAXPATHLEN];
                if (fcntl(m->st.fd[f], F_GETPATH, path) == -1) q4_die("F_GETPATH failed");
                const int fd = open(path, O_RDONLY);
                if (fd < 0 || fcntl(fd, F_NOCACHE, 1) == -1) q4_die("cannot open %s without caching", path);
                g->fd_x[f] = fd;
            }
    }
    if (g->slot * g->nslots > dev.maxBufferLength)
        q4_die("expert staging of %.0f MB exceeds Metal's buffer limit (%.0f MB)", g->slot * g->nslots / 1e6, dev.maxBufferLength / 1e6);
    g->staging = q4g_buf(g, g->slot * g->nslots);
    g->rows = q4_alloc(S * Q4_MAX_PLE_HEADS * sizeof(int64_t));
    g->ids_tk = q4_alloc(S * TK * sizeof(int));
    if (getenv("Q4G_PREDICT_OUT")) {
        g->pred_f = fopen(getenv("Q4G_PREDICT_OUT"), "wb");
        if (!g->pred_f) q4_die("cannot write %s", getenv("Q4G_PREDICT_OUT"));
        g->rlp = q4g_buf(g, (size_t)S * c->n_experts * 4);
        g->pred = q4_alloc((size_t)S * c->n_layers * Q4G_PRED_N * sizeof(int));
    }
    g->cpu.ple_prev[0] = g->cpu.ple_prev[1] = c->eos;
    g->mmap_reads = 1;
    g->gemm = 1;
    g->attn_grouped = 1;
    if (getenv("Q4G_DENSE_TT")) g->dense_tt = atoi(getenv("Q4G_DENSE_TT"));
    if (getenv("Q4G_EX_TT")) g->ex_tt_force = atoi(getenv("Q4G_EX_TT"));
}

// ---------------------------------------------------------------------------------------------
// Encoding helpers

static void q4g_groups(id<MTLComputeCommandEncoder> e, NSUInteger gx, NSUInteger gy, NSUInteger threads) {
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static void q4g_threads2(id<MTLComputeCommandEncoder> e, NSUInteger nx, NSUInteger ny) {
    [e dispatchThreads:MTLSizeMake(nx, ny, 1) threadsPerThreadgroup:MTLSizeMake(nx < 256 ? nx : 256, 1, 1)];
}

static void q4g_bind(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b, NSUInteger off, int i) { [e setBuffer:b offset:off atIndex:i]; }

// Y[t] = W X[t] for n_tok tokens (dense), X/Y row strides in floats.
// gemm_rows: the row count that picks the kernel, normally q->out. Rows stored apart from a tensor they
// belong to (the split inject rows) pass the whole tensor's, so they take its kernel and its exact sums.
static void q4g_mm_k(id<MTLComputeCommandEncoder> e, Q4GPU *g, const Q4GQ *q, id<MTLBuffer> x, NSUInteger xo, uint x_stride,
                     id<MTLBuffer> y, NSUInteger yo, uint y_stride, int n_tok, int gemm_rows) {
    if (g->gemm && n_tok > 1 && gemm_rows >= 64) {  // prefill GEMM, tiles of 64 rows x 32 or 64 tokens
        const int tt = g->dense_tt ? g->dense_tt : 32;  // 64-token tiles measured 2x slower (M2 Max)
        [e setComputePipelineState:g->p_mg[q->bits][tt == 64 ? 2 : tt == 32 ? 1 : 0]];
        q4g_bind(e, q->w.b, q->w.off, 0), q4g_bind(e, q->s.b, q->s.off, 1), q4g_bind(e, q->b.b, q->b.off, 2);
        q4g_bind(e, x, xo, 3), q4g_bind(e, y, yo, 4);
        Q4GMMArgs a = {(uint)q->out, (uint)q->in, (uint)n_tok, x_stride, y_stride, 0, 0, 1, 0};
        [e setBytes:&a length:sizeof a atIndex:5];
        q4g_bind(e, g->seg, 0, 6), q4g_bind(e, g->idx, 0, 7);
        [e dispatchThreadgroups:MTLSizeMake((q->out + 63) / 64, (n_tok + tt - 1) / tt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    const int T = n_tok == 1 ? 1 : 16;
    [e setComputePipelineState:g->p_mm[q->bits][T == 16]];
    q4g_bind(e, q->w.b, q->w.off, 0), q4g_bind(e, q->s.b, q->s.off, 1), q4g_bind(e, q->b.b, q->b.off, 2);
    q4g_bind(e, x, xo, 3), q4g_bind(e, y, yo, 4);
    Q4GMMArgs a = {(uint)q->out, (uint)q->in, (uint)n_tok, x_stride, y_stride, 0, 0, 1, 0};
    [e setBytes:&a length:sizeof a atIndex:5];
    q4g_bind(e, g->seg, 0, 6), q4g_bind(e, g->idx, 0, 7);
    [e dispatchThreadgroups:MTLSizeMake((q->out + 7) / 8, (n_tok + T - 1) / T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void q4g_mm(id<MTLComputeCommandEncoder> e, Q4GPU *g, const Q4GQ *q, id<MTLBuffer> x, NSUInteger xo, uint x_stride,
                   id<MTLBuffer> y, NSUInteger yo, uint y_stride, int n_tok) {
    q4g_mm_k(e, g, q, x, xo, x_stride, y, yo, y_stride, n_tok, q->out);
}

// Expert projection pj over the staged experts (segments in g->seg / g->idx); the grid comes from
// g->ind, which the CPU fills after routing (q4g_route_and_read). t16: 16 tokens per SIMD group.
static void q4g_mm_experts(id<MTLComputeCommandEncoder> e, Q4GPU *g, int l, int pj, id<MTLBuffer> x, uint x_stride, uint in_div,
                           id<MTLBuffer> y, uint y_stride, int t16) {
    const Q4ExpertProj *x_ = &g->m->L[l].ex[pj];
    const int in = x_->ngroups * g->m->c.group_size, bits = x_->packed * 32 / in;
    const int gemm = g->gemm && t16;  // prefill GEMM, tiles of 64 rows x ex_tt tokens (q4g_route_and_read sizes the grid)
    [e setComputePipelineState:gemm ? g->p_mg[bits][g->ex_tt == 64 ? 2 : g->ex_tt == 32 ? 1 : 0] : g->p_mm[bits][t16]];
    id<MTLBuffer> S = g->staging;
    q4g_bind(e, S, g->ex_off[pj][0], 0), q4g_bind(e, S, g->ex_off[pj][1], 1), q4g_bind(e, S, g->ex_off[pj][2], 2);
    q4g_bind(e, x, 0, 3), q4g_bind(e, y, 0, 4);
    Q4GMMArgs a = {(uint)x_->out, (uint)in, 0, x_stride, y_stride, (uint)g->slot, (uint)(g->slot / 2), in_div, 1};
    [e setBytes:&a length:sizeof a atIndex:5];
    q4g_bind(e, g->seg, 0, 6), q4g_bind(e, g->idx, 0, 7);
    [e dispatchThreadgroupsWithIndirectBuffer:g->ind indirectBufferOffset:pj * 12
                        threadsPerThreadgroup:MTLSizeMake(gemm ? 128 : 256, 1, 1)];
}

static void q4g_copy_rows_p(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> src, NSUInteger so,
                            uint src_stride, id<MTLBuffer> dst, NSUInteger dof, uint dst_stride, uint cols, uint rows) {
    [e setComputePipelineState:p];
    q4g_bind(e, src, so, 0), q4g_bind(e, dst, dof, 1);
    uint a[3] = {cols, src_stride, dst_stride};
    [e setBytes:a length:sizeof a atIndex:2];
    q4g_threads2(e, cols, rows);
}
static void q4g_copy_rows(id<MTLComputeCommandEncoder> e, Q4GPU *g, id<MTLBuffer> src, NSUInteger so, uint src_stride,
                          id<MTLBuffer> dst, NSUInteger dof, uint dst_stride, uint cols, uint rows) {
    q4g_copy_rows_p(e, g->p_copy, src, so, src_stride, dst, dof, dst_stride, cols, rows);
}

// Gated residual for S tokens: x = mix of the normalised streams; inject per stream when combining.
static void q4g_hc_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, const Q4GH *H, int S, id<MTLBuffer> x, id<MTLBuffer> inject) {
    const Q4Config *c = &g->m->c;
    const uint d = c->hidden, hc = c->hc, lr = c->hc_lowrank, nd = H->down.out + (H->split ? H->inj.out : 0);
    [e setComputePipelineState:g->p_norm];
    q4g_bind(e, g->h, 0, 0), q4g_bind(e, H->norm.b, H->norm.off, 1), q4g_bind(e, g->n, 0, 2);
    Q4GNormArgs na = {d, d, d, hc, c->eps};
    [e setBytes:&na length:sizeof na atIndex:3];
    q4g_groups(e, (NSUInteger)S * hc, 1, 256);
    q4g_mm_k(e, g, &H->down, g->n, 0, hc * d, g->dn, 0, nd, S, nd);
    if (H->split)  // the inject rows go after the down rows, as in the combined tensor
        q4g_mm_k(e, g, &H->inj, g->n, 0, hc * d, g->dn, (NSUInteger)H->down.out * 4, nd, S, nd);
    [e setComputePipelineState:g->p_premix];
    q4g_bind(e, g->dn, 0, 0), q4g_bind(e, g->t, 0, 1), q4g_bind(e, inject ? inject : g->ia, 0, 2);
    uint pa[4] = {lr, hc, (uint)(H->combine && inject), nd};
    [e setBytes:pa length:sizeof pa atIndex:3];
    q4g_threads2(e, lr + hc, S);
    q4g_mm(e, g, &H->up, g->t, 0, lr, g->wup, 0, hc * d, S);
    [e setComputePipelineState:g->p_mix];
    q4g_bind(e, g->wup, 0, 0), q4g_bind(e, g->n, 0, 1), q4g_bind(e, x, 0, 2);
    uint ma[2] = {d, hc};
    [e setBytes:ma length:sizeof ma atIndex:3];
    q4g_threads2(e, d, S);
}

static void q4g_inject_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int S, id<MTLBuffer> y, id<MTLBuffer> inject) {
    const Q4Config *c = &g->m->c;
    [e setComputePipelineState:g->p_inject];
    q4g_bind(e, g->h, 0, 0), q4g_bind(e, y, 0, 1), q4g_bind(e, inject, 0, 2);
    uint a[2] = {(uint)c->hidden, (uint)c->hc};
    [e setBytes:a length:sizeof a atIndex:3];
    q4g_threads2(e, (NSUInteger)c->hidden * c->hc, S);
}

static void q4g_gdn_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int l, int S) {
    const Q4Config *c = &g->m->c;
    Q4GL *G = &g->L[l];
    const uint d = c->hidden, nk = c->lin_nk, nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv;
    const uint cd = 2 * nk * dk + nv * dv, vd = nv * dv;
    q4g_mm(e, g, &G->qkv, g->xa, 0, d, g->qkv, 0, cd, S);
    q4g_mm(e, g, &G->z, g->xa, 0, d, g->z, 0, vd, S);
    q4g_mm(e, g, &G->a, g->xa, 0, d, g->av, 0, nv, S);
    q4g_mm(e, g, &G->b, g->xa, 0, d, g->bv, 0, nv, S);
    [e setComputePipelineState:g->p_conv];
    q4g_bind(e, g->qkv, 0, 0), q4g_bind(e, G->conv_state, 0, 1), q4g_bind(e, G->conv_w.b, G->conv_w.off, 2);
    q4g_bind(e, g->cout, 0, 3);
    uint ca[3] = {cd, (uint)c->lin_conv, (uint)S};
    [e setBytes:ca length:sizeof ca atIndex:4];
    q4g_threads2(e, cd, 1);
    [e setComputePipelineState:g->p_qknorm];
    q4g_bind(e, g->cout, 0, 0);
    uint qa[3] = {nk, dk, cd};
    [e setBytes:qa length:sizeof qa atIndex:1];
    q4g_groups(e, 2 * nk, S, 256);
    [e setComputePipelineState:g->p_gates];
    q4g_bind(e, g->av, 0, 0), q4g_bind(e, g->bv, 0, 1), q4g_bind(e, G->A_log.b, G->A_log.off, 2);
    q4g_bind(e, G->dt_bias.b, G->dt_bias.off, 3), q4g_bind(e, g->gg, 0, 4), q4g_bind(e, g->beta, 0, 5);
    [e setBytes:&nv length:4 atIndex:6];
    q4g_threads2(e, nv, S);
    [e setComputePipelineState:g->p_scan];
    q4g_bind(e, G->ssm, 0, 0), q4g_bind(e, g->cout, 0, 1), q4g_bind(e, g->gg, 0, 2), q4g_bind(e, g->beta, 0, 3);
    q4g_bind(e, g->yv, 0, 4);
    uint sa[4] = {nk, nv, dv, (uint)S};
    [e setBytes:sa length:sizeof sa atIndex:5];
    [e setBytes:&cd length:4 atIndex:6];
    q4g_groups(e, nv, dv / 32, 128);
    [e setComputePipelineState:g->p_outnorm];
    q4g_bind(e, g->yv, 0, 0), q4g_bind(e, g->z, 0, 1), q4g_bind(e, G->gnorm.b, G->gnorm.off, 2);
    uint oa[3] = {dv, (uint)c->out_gate_sigmoid, nv};
    [e setBytes:oa length:sizeof oa atIndex:3];
    float eps = c->eps;
    [e setBytes:&eps length:4 atIndex:4];
    q4g_groups(e, nv, S, 256);
    q4g_mm(e, g, &G->out_proj, g->yv, 0, vd, g->ya, 0, d, S);
}

static void q4g_rope_enc_p(id<MTLComputeCommandEncoder> e, Q4GPU *g, id<MTLComputePipelineState> p, id<MTLBuffer> in, NSUInteger io,
                           uint in_stride, uint in_tok, Q4GB w, id<MTLBuffer> out, NSUInteger oo, uint out_stride, uint out_tok,
                           int heads, uint D, int S, uint pos0) {
    const Q4Config *c = &g->m->c;
    [e setComputePipelineState:p];
    q4g_bind(e, in, io, 0), q4g_bind(e, w.b, w.off, 1), q4g_bind(e, out, oo, 2), q4g_bind(e, g->rope, 0, 4);
    Q4GRopeArgs a = {D, in_stride, out_stride, (uint)c->rotary_dim, in_tok, out_tok, pos0, 0, c->eps};
    [e setBytes:&a length:sizeof a atIndex:3];
    q4g_groups(e, heads, S, 256);
}
static void q4g_rope_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, id<MTLBuffer> in, NSUInteger io, uint in_stride, uint in_tok,
                         Q4GB w, id<MTLBuffer> out, NSUInteger oo, uint out_stride, uint out_tok, int heads, uint D, int S, uint pos0) {
    q4g_rope_enc_p(e, g, g->p_rope, in, io, in_stride, in_tok, w, out, oo, out_stride, out_tok, heads, D, S, pos0);
}

// Forced QSA selection (parity bisection, q4_force_qsa from qwen4_ref.h): the oracle's blocks for the
// chunk's queries go to fsel, which attention then reads; the GPU's own choice stays in selb.
// All queries that select must be covered; otherwise the chunk runs unforced.
static int q4g_forced_qsa(Q4GPU *g, int l, int pos0, int S, int fill) {
    const Q4Config *c = &g->m->c;
    const int R = c->idx_ratio, KB = c->idx_budget / R;
    if (!q4_force_qsa[l] || (pos0 + S) / R <= KB) return 0;
    if (pos0 + S > q4_force_qsa_n) return 0;
    if (!fill) return 1;
    int *fs = g->fsel.contents;
    for (int t = 0; t < S; t++) {
        const int p = pos0 + t, nc = (p + 1) / R;
        if (nc <= KB) continue;
        const int *f = q4_force_qsa[l] + (size_t)p * KB;
        for (int i = 0; i < KB; i++)
            if (f[i] < 0 || f[i] >= nc) q4_die("forced QSA block %d at layer %d pos %d is not eligible", f[i], l, p);
        memcpy(fs + (size_t)t * KB, f, KB * sizeof(int));
    }
    return 1;
}

static void q4g_qsa_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int l, int pos0, int S, int forced) {
    const Q4Config *c = &g->m->c;
    Q4GL *G = &g->L[l];
    const uint d = c->hidden, H = c->n_heads, KV = c->n_kv, D = c->head_dim, IH = c->idx_heads, ID = c->idx_dim;
    const uint R = c->idx_ratio, KB = c->idx_budget / R, kvd = KV * D, iqd = (IH + 1) * ID;
    if (pos0 + S > g->cap) q4_die("context full (%d)", g->cap);
    q4g_mm(e, g, &G->q, g->xa, 0, d, g->qraw, 0, 2 * H * D, S);
    q4g_mm(e, g, &G->k, g->xa, 0, d, g->kraw, 0, kvd, S);
    q4g_mm(e, g, &G->v, g->xa, 0, d, g->vraw, 0, kvd, S);
    q4g_mm(e, g, &G->idx, g->xa, 0, d, g->iqraw, 0, iqd, S);
    q4g_rope_enc(e, g, g->qraw, 0, 2 * D, 2 * H * D, G->q_norm, g->qr, 0, D, H * D, H, D, S, pos0);
    const NSUInteger es = g->kv_half ? 2 : 4;  // K / V cache element size
    q4g_rope_enc_p(e, g, g->kv_half ? g->p_rope_h : g->p_rope, g->kraw, 0, D, kvd, G->k_norm, G->kc, (NSUInteger)pos0 * kvd * es,
                   D, kvd, KV, D, S, pos0);
    q4g_copy_rows_p(e, g->kv_half ? g->p_copy_h : g->p_copy, g->vraw, 0, kvd, G->vc, (NSUInteger)pos0 * kvd * es, kvd, kvd, S);
    q4g_copy_rows(e, g, g->iqraw, IH * ID * 4, iqd, G->raw, (NSUInteger)pos0 * ID * 4, ID, ID, S);
    const uint nb0 = pos0 / R, nb1 = (pos0 + S) / R;  // blocks completing in this chunk
    if (nb1 > nb0) {
        [e setComputePipelineState:g->p_blockkey];
        q4g_bind(e, G->raw, 0, 0), q4g_bind(e, G->ik_norm.b, G->ik_norm.off, 1), q4g_bind(e, G->bk, 0, 2);
        q4g_bind(e, g->rope, 0, 4);
        Q4GRopeArgs a = {ID, R, nb0, (uint)c->rotary_dim, 0, 0, 0, 0, c->eps};
        [e setBytes:&a length:sizeof a atIndex:3];
        q4g_groups(e, nb1 - nb0, 1, 256);
    }
    Q4GQsaArgs qa = {H, KV, D, R, KB, (uint)pos0, IH, ID, (uint)g->sc_stride, 1.f / sqrtf((float)D)};
    if (nb1 > KB) {  // some query selects
        q4g_rope_enc(e, g, g->iqraw, 0, ID, iqd, G->iq_norm, g->iq, 0, ID, IH * ID, IH, ID, S, pos0);
        [e setComputePipelineState:g->p_scores];
        q4g_bind(e, g->iq, 0, 0), q4g_bind(e, G->bk, 0, 1), q4g_bind(e, g->scores, 0, 2);
        [e setBytes:&qa length:sizeof qa atIndex:3];
        q4g_threads2(e, nb1, S);
        [e setComputePipelineState:g->p_topk];
        q4g_bind(e, g->scores, 0, 0), q4g_bind(e, g->selb, 0, 1);
        [e setBytes:&qa length:sizeof qa atIndex:2];
        q4g_groups(e, 1, S, 1024);
    }
    // qsa_attn_g (one threadgroup per KV head) for prefill. For small chunks it launches too few
    // threadgroups (2 per token): decode at 6K context measured 17.8 tok/s with it, 19.1 with qsa_attn.
    const int grouped = g->attn_grouped && D == 256 && H == 8 * KV && S >= 16;
    if (g->attn_grouped && D == 256 && H == 8 * KV && S < 16) {  // split-K over 8 parts, then merge
        [e setComputePipelineState:g->kv_half ? g->p_attn_part_h : g->p_attn_part];
        q4g_bind(e, g->qr, 0, 0), q4g_bind(e, G->kc, 0, 1), q4g_bind(e, G->vc, 0, 2);
        q4g_bind(e, forced ? g->fsel : g->selb, 0, 3), q4g_bind(e, g->attp, 0, 4);
        [e setBytes:&qa length:sizeof qa atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(KV, S, Q4G_QSA_PARTS) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:g->p_attn_merge];
        q4g_bind(e, g->attp, 0, 0), q4g_bind(e, g->qraw, 0, 1), q4g_bind(e, g->att, 0, 2);
        [e setBytes:&qa length:sizeof qa atIndex:3];
        q4g_groups(e, H, S, 256);
        q4g_mm(e, g, &G->o, g->att, 0, H * D, g->ya, 0, d, S);
        return;
    }
    [e setComputePipelineState:grouped ? (g->kv_half ? g->p_attn_g_h : g->p_attn_g) : (g->kv_half ? g->p_attn_h : g->p_attn)];
    q4g_bind(e, g->qr, 0, 0), q4g_bind(e, G->kc, 0, 1), q4g_bind(e, G->vc, 0, 2);
    q4g_bind(e, forced ? g->fsel : g->selb, 0, 3), q4g_bind(e, g->qraw, 0, 4), q4g_bind(e, g->att, 0, 5);
    [e setBytes:&qa length:sizeof qa atIndex:6];
    q4g_groups(e, grouped ? KV : H, S, 256);
    q4g_mm(e, g, &G->o, g->att, 0, H * D, g->ya, 0, d, S);
}

// Engram rows for the chunk (hashed, read and dequantised on the CPU) into pemb.
static void q4g_engram_cpu(Q4GPU *g, const int *ids, int S) {
    Q4Model *m = g->m;
    Q4Engram *E = &m->ple;
    const int nh = E->n_heads, hd = E->head_dim, pd = m->c.ple_dim;
    int64_t *rows = g->rows;
    q4_engram_rows(m, &g->cpu, ids, S, rows);
    q4_engram_advance(&g->cpu, ids, S);
    float *emb = g->pemb.contents;
    dispatch_apply((size_t)S * nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t t = i / nh, h = i % nh;
        const int wb = E->packed * 4, sb = E->ngroups * 2;
        uint8_t w[512];
        uint16_t sc[16], bi[16];
        int file;
        uint64_t wo, so, bo;
        q4_engram_loc(E, (int)h, rows[i], &file, &wo, &so, &bo);
        const int fd = m->st.fd[file];
        q4_pread_all(fd, w, wb, wo);
        q4_pread_all(fd, sc, sb, so);
        q4_pread_all(fd, bi, sb, bo);
        QT q = q4_qt_from((const uint32_t *)w, sc, bi, 1, E->packed, E->ngroups, m->c.group_size);
        q4_deq_row(&q, 0, emb + t * pd + h * hd);
    });
}

static void q4g_engram_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int S) {
    const Q4Config *c = &g->m->c;
    const uint d = c->hidden, hcd = c->hc * d;
    q4g_mm(e, g, &g->ple_key, g->pemb, 0, c->ple_dim, g->pkey, 0, hcd, S);
    q4g_mm(e, g, &g->ple_val, g->pemb, 0, c->ple_dim, g->pval, 0, d, S);
    [e setComputePipelineState:g->p_plegate];
    q4g_bind(e, g->pkey, 0, 0), q4g_bind(e, g->h, 0, 1), q4g_bind(e, g->pval, 0, 2);
    q4g_bind(e, g->ple_nk.b, g->ple_nk.off, 3), q4g_bind(e, g->ple_nq.b, g->ple_nq.off, 4);
    q4g_bind(e, g->ple_nc.b, g->ple_nc.off, 5), q4g_bind(e, g->pgated, 0, 6), q4g_bind(e, g->pnc, 0, 7);
    uint ga[2] = {d, (uint)c->hc};
    [e setBytes:ga length:sizeof ga atIndex:8];
    float eps = c->eps;
    [e setBytes:&eps length:4 atIndex:9];
    q4g_groups(e, c->hc, S, 256);
    [e setComputePipelineState:g->p_pleconv];
    q4g_bind(e, g->pnc, 0, 0), q4g_bind(e, g->pgated, 0, 1), q4g_bind(e, g->pstate, 0, 2);
    q4g_bind(e, g->ple_cw.b, g->ple_cw.off, 3), q4g_bind(e, g->h, 0, 4), q4g_bind(e, g->pout, 0, 5);
    uint ca[4] = {hcd, (uint)c->ple_conv_k, (uint)c->ngram, (uint)S};
    [e setBytes:ca length:sizeof ca atIndex:6];
    q4g_threads2(e, hcd, 1);
}

// CPU, after layer l's router logits: top-k per token (ties to the lower index; forced routing
// substitutes the oracle's experts), softmax weights, the per-expert segments, and one pread of
// every expert the chunk uses into the staging slots. Returns the number of experts used.
// Are all pages of [p, p + n) in memory? (mincore on the shard mapping)
static int q4g_resident(const uint8_t *p, size_t n) {
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(q4g_page - 1);
    const size_t len = ((uintptr_t)p + n - a + q4g_page - 1) & ~(q4g_page - 1), np = len / q4g_page;
    char vec[np];
    if (mincore((void *)a, len, vec)) return 0;
    for (size_t i = 0; i < np; i++)
        if (!(vec[i] & MINCORE_INCORE)) return 0;
    return 1;
}

// Records the first expert-read failure (any thread); the caller dies after the reads.
static void q4g_io_fail(Q4GPU *g, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void q4g_io_fail(Q4GPU *g, const char *fmt, ...) {
    if (__atomic_exchange_n(&g->io_err, 1, __ATOMIC_ACQ_REL)) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g->io_err_msg, sizeof g->io_err_msg, fmt, ap);
    va_end(ap);
}

// Expert bytes into staging: from the mapping when resident (a plain copy), else pread. Never dies
// (it runs on the I/O threads): returns 0, or -1 after q4g_io_fail.
static int q4g_fetch(Q4GPU *g, int file, uint8_t *dst, size_t n, uint64_t off) {
    if (q4g_fail_read > 0 && __atomic_sub_fetch(&q4g_fail_read, 1, __ATOMIC_RELAXED) == 0) {
        memset(dst, 0xA5, n / 2);  // a partial read, as a failing device might leave
        q4g_io_fail(g, "injected read failure (Q4G_FAIL_READ)");
        return -1;
    }
    const uint8_t *map = g->m->st.map[file];
    if (g->mmap_reads && map && q4g_resident(map + off, n)) {
        const uint8_t *src = map + off;
        memcpy(dst, src, n);
        __atomic_fetch_add(&g->io_hit, n, __ATOMIC_RELAXED);
        return 0;
    }
    for (size_t done = 0; done < n;) {
        const ssize_t r = pread(g->fd_x[file], dst + done, n - done, off + done);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            q4g_io_fail(g, "pread of %zu bytes at %llu failed (got %zd, %s)", n, (unsigned long long)(off + done), r,
                        r < 0 ? strerror(errno) : "end of file");
            return -1;
        }
        done += (size_t)r;
    }
    __atomic_fetch_add(&g->io_miss, n, __ATOMIC_RELAXED);
    return 0;
}

// Forget every pooled expert (after an error, a slot may hold a partial read).
static void q4g_pool_clear(Q4GPU *g) {
    if (!g->pool_n) return;
    const int all = g->m->c.n_layers * g->m->c.n_experts;
    for (int x = 0; x < all; x++) g->pool_slot[x] = -1;
    for (int s = 0; s < g->pool_n; s++) g->pool_ex[s] = -1;
}

// After an error (q4_die longjmps out of the hand-offs): let the chunk's command buffer run to its end
// (it would wait on the hand-off events forever and block the queue), then drop it.
static void q4g_release(Q4GPU *g) {
    if (g->ev.signaledValue < g->evv) g->ev.signaledValue = g->evv;
    if (g->cb_live) {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)g->cb_live;
        g->cb_live = NULL;
        [cb waitUntilCompleted];
    }
}

static void q4g_pool_front(Q4GPU *g, int s) {
    if (g->pool_head == s) return;
    const int p = g->pool_prev[s], n = g->pool_next[s];
    if (p >= 0) g->pool_next[p] = n;
    if (n >= 0) g->pool_prev[n] = p; else g->pool_tail = p;
    g->pool_prev[s] = -1, g->pool_next[s] = g->pool_head;
    g->pool_prev[g->pool_head] = s, g->pool_head = s;
}

static int q4g_route_and_read(Q4GPU *g, int l, int pos0, int S) {
    const Q4Config *c = &g->m->c;
    Q4Model *m = g->m;
    const int E = c->n_experts, TK = c->topk;
    const float *lg_all = g->rl.contents;
    float *w = g->wts.contents;
    int *ids = g->ids_tk;
    dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const float *lg = lg_all + t * E;
        Q4Score sc[E];
        for (int e = 0; e < E; e++) sc[e] = (Q4Score){lg[e], e};
        qsort(sc, E, sizeof(Q4Score), q4_score_cmp);
        const int p = pos0 + (int)t;
        if (q4_force_router && p < q4_force_n) {
            const int *f = q4_force_router + ((size_t)p * c->n_layers + l) * TK;
            int same = 1;
            for (int k = 0; k < TK && same; k++) {
                int found = 0;
                for (int j = 0; j < TK; j++) found |= sc[j].n == f[k];
                same = found;
            }
            if (!same) {
                float lowest = INFINITY;
                for (int k = 0; k < TK; k++) lowest = fminf(lowest, lg[f[k]]);
                const double gap = sc[TK - 1].s - lowest, rel = gap / fmax(fabs(sc[TK - 1].s), 1e-6);
                @synchronized(q4g_keep) {
                    q4_forced_flips++;
                    if (gap > q4_forced_max_gap) q4_forced_max_gap = gap;
                    if (rel > q4_forced_max_rel) q4_forced_max_rel = rel;
                }
                fprintf(stderr, "    forced routing: layer %d pos %d, logit gap %.3g (rel %.3g)\n", l, p, gap, rel);
            }
            for (int k = 0; k < TK; k++) sc[k] = (Q4Score){lg[f[k]], f[k]};
            qsort(sc, TK, sizeof(Q4Score), q4_score_cmp);
        }
        float mx = sc[0].s, den = 0;
        for (int k = 0; k < TK; k++) den += expf(sc[k].s - mx);
        for (int k = 0; k < TK; k++) w[t * TK + k] = expf(sc[k].s - mx) / den, ids[t * TK + k] = sc[k].n;
    });
    // Segments: experts in ascending id; within an expert, (token, slot) pairs in ascending order.
    int count[E], slot_of[E], used_[E], *used = used_;
    memset(count, 0, sizeof count);
    for (int i = 0; i < S * TK; i++) count[ids[i]]++;
    int *seg = g->seg.contents, *idx = g->idx.contents, nu = 0, off = 0, mx = 0;
    for (int e = 0; e < E; e++) {
        slot_of[e] = -1;
        if (!count[e]) continue;
        if (nu >= g->nslots) q4_die("more experts than staging slots");
        slot_of[e] = nu, used[nu] = e;
        seg[3 * nu] = off, seg[3 * nu + 1] = 0, seg[3 * nu + 2] = nu;
        off += count[e];
        if (count[e] > mx) mx = count[e];
        nu++;
    }
    for (int i = 0; i < S * TK; i++) {
        const int s = slot_of[ids[i]];
        idx[seg[3 * s] + seg[3 * s + 1]++] = i;
    }
    const int T = S == 1 ? 1 : g->gemm ? g->ex_tt : 16;  // as q4g_mm_experts chooses
    uint32_t *ind = g->ind.contents;
    for (int pj = 0; pj < 3; pj++)
        ind[3 * pj] = g->gemm && T > 1 ? (m->L[l].ex[pj].out + 63) / 64 : (m->L[l].ex[pj].out + 7) / 8,
        ind[3 * pj + 1] = nu, ind[3 * pj + 2] = (mx + T - 1) / T;
    const Q4Layer *L = &m->L[l];
    // Slots. Without the pool, segment k is slot k. With it, resident experts are used in place and
    // each miss takes the least recently used slot not pinned by this layer.
    int miss_[E], *miss = miss_, nm = 0;
    if (g->pool_n) {
        const unsigned stamp = ++g->pool_stamp;
        for (int k = 0; k < nu; k++) {
            const int s = g->pool_slot[l * E + used[k]];
            if (s < 0) {
                miss[nm++] = k;
                continue;
            }
            g->pool_pin[s] = stamp, seg[3 * k + 2] = s;
            if (S == 1) q4g_pool_front(g, s);
        }
        for (int j = 0; j < nm; j++) {
            const int k = miss[j], x = l * E + used[k];
            int s = g->pool_tail;
            while (s >= 0 && g->pool_pin[s] == stamp) s = g->pool_prev[s];
            if (s < 0) q4_die("expert pool: no free slot");
            if (g->pool_ex[s] >= 0) g->pool_slot[g->pool_ex[s]] = -1;
            g->pool_ex[s] = x, g->pool_slot[x] = s, g->pool_pin[s] = stamp, seg[3 * k + 2] = s;
            if (S == 1) q4g_pool_front(g, s);
        }
        g->pool_hit_bytes += (uint64_t)(nu - nm) * L->expert_bytes;
    } else
        for (int k = 0; k < nu; k++) miss[nm++] = k;
    double t0 = q4_now_s();
    uint8_t *Sb = g->staging.contents;
    q4g_par((size_t)nm * 3, ^(size_t i) {
        const int k = miss[i / 3], pj = (int)i % 3, e = used[k];
        const Q4ExpertProj *x = &L->ex[pj];
        uint8_t *slot = Sb + (size_t)seg[3 * k + 2] * g->slot;
        const double r0 = q4_now_s();
        if (q4g_fetch(g, x->file, slot + g->ex_off[pj][0], x->w_stride, x->w_off + (uint64_t)e * x->w_stride) ||
            q4g_fetch(g, x->file, slot + g->ex_off[pj][1], x->s_stride, x->s_off + (uint64_t)e * x->s_stride) ||
            q4g_fetch(g, x->file, slot + g->ex_off[pj][2], x->b_stride, x->b_off + (uint64_t)e * x->b_stride))
            return;
        const double us = (q4_now_s() - r0) * 1e6;
        int bkt = 0;
        while (bkt < 23 && us >= (double)(2u << bkt)) bkt++;
        __atomic_fetch_add(&g->lat_hist[bkt], 1, __ATOMIC_RELAXED);
        if (q4_verify_reads && m->st.map[x->file]) {
            const uint8_t *map = m->st.map[x->file];
            if (memcmp(slot + g->ex_off[pj][0], map + x->w_off + (uint64_t)e * x->w_stride, x->w_stride) ||
                memcmp(slot + g->ex_off[pj][1], map + x->s_off + (uint64_t)e * x->s_stride, x->s_stride) ||
                memcmp(slot + g->ex_off[pj][2], map + x->b_off + (uint64_t)e * x->b_stride, x->b_stride))
                q4g_io_fail(g, "expert read mismatch: layer %d expert %d part %d", l, e, pj);
        }
    });
    g->t_io += q4_now_s() - t0;
    if (__atomic_load_n(&g->io_err, __ATOMIC_ACQUIRE)) {  // unmap the slots that were being filled, then die
        for (int j = 0; j < nm && g->pool_n; j++) {
            const int s = seg[3 * miss[j] + 2];
            if (g->pool_ex[s] >= 0) g->pool_slot[g->pool_ex[s]] = -1;
            g->pool_ex[s] = -1;
        }
        char msg[sizeof g->io_err_msg];
        memcpy(msg, g->io_err_msg, sizeof msg);
        g->io_err = 0;
        q4_die("%s", msg);
    }
    g->io_bytes += (uint64_t)nu * L->expert_bytes;
    return nu;
}

static void q4g_moe_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int l, int S) {
    const Q4Config *c = &g->m->c;
    const uint d = c->hidden, TK = c->topk, MI = c->moe_inter;
    const int t16 = S > 1;
    q4g_mm_experts(e, g, l, 0, g->xm, d, TK, g->g8, MI, t16);
    q4g_mm_experts(e, g, l, 1, g->xm, d, TK, g->u8, MI, t16);
    [e setComputePipelineState:g->p_swiglu];
    q4g_bind(e, g->g8, 0, 0), q4g_bind(e, g->u8, 0, 1), q4g_bind(e, g->act, 0, 2);
    uint na = S * TK * MI;
    [e setBytes:&na length:4 atIndex:3];
    q4g_threads2(e, na, 1);
    q4g_mm_experts(e, g, l, 2, g->act, MI, 1, g->eo, d, t16);
}

// Shared expert and the combine into ym.
static void q4g_moe_shared_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int l, int S) {
    const Q4Config *c = &g->m->c;
    Q4GL *G = &g->L[l];
    const uint d = c->hidden, SI = c->shared_inter;
    q4g_mm(e, g, &G->sh_gate, g->xm, 0, d, g->shg, 0, SI, S);
    q4g_mm(e, g, &G->sh_up, g->xm, 0, d, g->shu, 0, SI, S);
    [e setComputePipelineState:g->p_swiglu];
    q4g_bind(e, g->shg, 0, 0), q4g_bind(e, g->shu, 0, 1), q4g_bind(e, g->sha, 0, 2);
    uint ns = S * SI;
    [e setBytes:&ns length:4 atIndex:3];
    q4g_threads2(e, ns, 1);
    q4g_mm(e, g, &G->sh_down, g->sha, 0, SI, g->sh, 0, d, S);
    q4g_mm(e, g, &G->sh_gs, g->xm, 0, d, g->sgt, 0, 1, S);
}

// ym = routed experts weighted + gated shared expert.
static void q4g_moe_combine_enc(id<MTLComputeCommandEncoder> e, Q4GPU *g, int S) {
    const Q4Config *c = &g->m->c;
    const uint d = c->hidden, TK = c->topk;
    [e setComputePipelineState:g->p_combine];
    q4g_bind(e, g->eo, 0, 0), q4g_bind(e, g->wts, 0, 1), q4g_bind(e, g->sh, 0, 2), q4g_bind(e, g->sgt, 0, 3);
    q4g_bind(e, g->ym, 0, 4);
    uint ma[2] = {d, TK};
    [e setBytes:ma length:sizeof ma atIndex:5];
    q4g_threads2(e, d, S);
}

// ---------------------------------------------------------------------------------------------
// One chunk

static void q4g_wait(Q4GPU *g, id<MTLCommandBuffer> cb) {
    double t0 = q4_now_s();
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError)
        q4_die("Metal command buffer failed: %s", cb.error.localizedDescription.UTF8String);
    g->t_gpu += q4_now_s() - t0;
    g->t_busy += cb.GPUEndTime - cb.GPUStartTime;
    g->n_cb++;
}

// Spin until the GPU signals v (the GPU is then waiting for the CPU).
static void q4g_spin(Q4GPU *g, id<MTLCommandBuffer> cb, uint64_t v) {
    double t0 = q4_now_s();
    for (long n = 1; g->ev.signaledValue < v; n++)
        if (!(n & 4095) && cb.status >= MTLCommandBufferStatusCompleted && g->ev.signaledValue < v)
            q4_die("Metal command buffer ended before the layer hand-off (%s)",
                   cb.error ? cb.error.localizedDescription.UTF8String : "no error reported");
    g->t_gpu += q4_now_s() - t0;
}

static void q4g_dump(Q4Dump *D, int l, const char *what, id<MTLBuffer> b, int S, int dim, int pos0) {
    if (!D || !D->dir) return;
    char name[64];
    if (l >= 0) snprintf(name, sizeof name, "L%d.%s", l, what);
    else snprintf(name, sizeof name, "%s", what);
    q4_dump_rows(D, name, b.contents, S, dim, pos0);
}

// Top-k (descending; ties to the lower id) and log-sum-exp of one row of logits.
static void q4g_topk_row(const float *lg, int V, int TOPK, int *ti, float *tv, float *lse) {
    for (int k = 0; k < TOPK; k++) tv[k] = -INFINITY, ti[k] = -1;
    double mx = -INFINITY;
    for (int i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
    double sum = 0;
    for (int i = 0; i < V; i++) {
        sum += exp((double)lg[i] - mx);
        if (lg[i] > tv[TOPK - 1]) {
            int k = TOPK - 1;
            while (k > 0 && tv[k - 1] < lg[i]) tv[k] = tv[k - 1], ti[k] = ti[k - 1], k--;
            tv[k] = lg[i], ti[k] = i;
        }
    }
    *lse = (float)(mx + log(sum));
}

static const char *q4g_prof_names[16] = {"embed+engram", "hc_attn", "gdn", "qsa", "inject+hc_mlp", "router",
                                          "experts+combine", "shared expert", "mixer+lm_head"};

// Profiling: end the command buffer here and charge its GPU time to component k.
static void q4g_cut(Q4GPU *g, id<MTLCommandBuffer> __strong *cb, id<MTLComputeCommandEncoder> __strong *e, int k) {
    if (!g->profile) return;
    [*e endEncoding];
    [*cb commit];
    [*cb waitUntilCompleted];
    if ((*cb).status == MTLCommandBufferStatusError) q4_die("Metal command buffer failed");
    g->prof_t[k] += (*cb).GPUEndTime - (*cb).GPUStartTime, g->prof_n[k]++;
    *cb = [g->queue commandBufferWithUnretainedReferences];
    *e = [*cb computeCommandEncoder];
}

// The CPU side of layer l's hand-off: dumps, QSA bookkeeping, routing and expert reads, forced QSA
// selection for the next layer.
static void q4g_handoff(Q4GPU *g, int l, int pos0, int S, Q4Dump *D, const int *forced) {
    Q4Model *m = g->m;
    const Q4Config *c = &m->c;
    const int d = c->hidden, hc = c->hc, hcd = hc * d, TK = c->topk, NL = c->n_layers;
    const int R = c->idx_ratio, KB = c->idx_budget / R;
    const int dumping = D && D->dir;
    const double tc = q4_now_s(), io0 = g->t_io;
    if (dumping) {
        if (l > 0) {
            q4g_dump(D, l - 1, "moe_out", g->ym, S, d, pos0);
            q4g_dump(D, l - 1, "h_out", g->hin, S, hcd, pos0);
        }
        q4g_dump(D, l, "h_in", g->hin, S, hcd, pos0);
        if (l == c->ple_layer) q4g_dump(D, l, "ple", g->pout, S, hcd, pos0);
        q4g_dump(D, l, "attn_x", g->xa, S, d, pos0);
        q4g_dump(D, l, "attn_inject", g->ia, S, hc, pos0);
        q4g_dump(D, l, "attn_out", g->ya, S, d, pos0);
        q4g_dump(D, l, "mlp_x", g->xm, S, d, pos0);
        q4g_dump(D, l, "mlp_inject", g->im, S, hc, pos0);
    }
    if (c->is_attn[l] && (forced[l] || (D && D->qsa[l]))) {  // QSA selection: dump; log forced overrides
        const int *mine = g->selb.contents, *fs = g->fsel.contents;
        const float *scr = g->scores.contents;
        for (int t = 0; t < S; t++) {
            const int p = pos0 + t, nc = (p + 1) / R;
            const int *sl = mine + (size_t)t * KB;
            if (forced[l] && nc > KB && memcmp(sl, fs + (size_t)t * KB, KB * sizeof(int))) {
                const float *sc = scr + (size_t)t * g->sc_stride;
                const int *f = fs + (size_t)t * KB;
                float kth = INFINITY, lowest = INFINITY;
                for (int i = 0; i < KB; i++) kth = fminf(kth, sc[sl[i]]), lowest = fminf(lowest, sc[f[i]]);
                q4_qsa_flips++;
                if (kth - lowest > q4_qsa_max_gap) q4_qsa_max_gap = kth - lowest;
                fprintf(stderr, "    forced QSA selection: layer %d pos %d, score gap %.3g\n", l, p, kth - lowest);
            }
            if (D && D->qsa[l] && p < D->S) {
                int *sd = D->qsa[l] + (size_t)p * KB;
                if (nc > KB) memcpy(sd, sl, KB * sizeof(int));
                else {
                    for (int i = 0; i < KB; i++) sd[i] = i < nc ? i : -1;
                    qsort(sd, KB, sizeof(int), q4_int_cmp);
                }
            }
        }
    }
    q4g_route_and_read(g, l, pos0, S);
    if (g->pred_f) {
        const int E = c->n_experts;
        if (l == 0)
            for (int t = 0; t < S; t++)
                for (int k = 0; k < Q4G_PRED_N; k++) g->pred[((size_t)t * NL) * Q4G_PRED_N + k] = -1;
        if (l + 1 < NL)
            dispatch_apply(S, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
                const float *lg = (const float *)g->rlp.contents + t * E;
                Q4Score sc[E];
                for (int x = 0; x < E; x++) sc[x] = (Q4Score){lg[x], x};
                qsort(sc, E, sizeof(Q4Score), q4_score_cmp);
                for (int k = 0; k < Q4G_PRED_N; k++) g->pred[((size_t)t * NL + l + 1) * Q4G_PRED_N + k] = sc[k].n;
            });
    }
    if (D && D->router)
        for (int t = 0; t < S; t++)
            if (pos0 + t < D->S)
                memcpy(D->router + ((size_t)(pos0 + t) * NL + l) * TK, g->ids_tk + (size_t)t * TK, TK * sizeof(int));
    if (l + 1 < NL && forced[l + 1]) q4g_forced_qsa(g, l + 1, pos0, S, 1);
    g->t_cpu += q4_now_s() - tc - (g->t_io - io0);
}

// Runs S tokens (S <= smax) at positions g->pos ..; with top_ids, the top-TOPK logits and the
// log-sum-exp of every position (last_only: of the last position only, into row 0).
// One command buffer for the chunk: after each layer's router logits the GPU signals g->ev and waits;
// the CPU routes, reads the experts, sets the expert grids and signals back.
static void q4g_forward(Q4GPU *g, const int *ids, int S, Q4Dump *D, int TOPK, int *top_ids, float *top_vals, float *lse,
                        int last_only) {
    Q4Model *m = g->m;
    const Q4Config *c = &m->c;
    const int d = c->hidden, hc = c->hc, hcd = hc * d, pos0 = g->pos, NL = c->n_layers;
    if (S < 1 || S > g->smax) q4_die("chunk of %d tokens (max %d)", S, g->smax);
    g->ex_tt = g->ex_tt_force ? g->ex_tt_force : 16;  // 32 measured no faster, even at chunk 2048
    if (pos0 + S > g->cap) q4_die("context full (%d)", g->cap);
    const int dumping = D && D->dir;
    if (dumping && !g->hin) g->hin = q4g_buf(g, (size_t)g->smax * hcd * 4);  // only dumps read it
    double tc = q4_now_s();
    float *h = g->h.contents;
    for (int t = 0; t < S; t++) {
        if (ids[t] < 0 || ids[t] >= c->vocab) q4_die("token id %d out of range", ids[t]);
        float *ht = h + (size_t)t * hcd;
        q4_deq_row(&m->embed, ids[t], ht);
        for (int s = 1; s < hc; s++) memcpy(ht + (size_t)s * d, ht, d * 4);
    }
    if (dumping) {  // the embedding is stream 0 of h
        char name[] = "emb";
        for (int t = 0; t < S; t++) q4_dump_rows(D, name, h + (size_t)t * hcd, 1, d, pos0 + t);
    }
    const int has_ple = c->ple_layer >= 0 && c->ple_layer < NL;
    if (has_ple) q4g_engram_cpu(g, ids, S);
    if (has_ple && D && D->engram)
        for (int t = 0; t < S; t++)
            if (pos0 + t < D->S) memcpy(D->engram + (size_t)(pos0 + t) * m->ple.n_heads, g->rows + (size_t)t * m->ple.n_heads,
                                        m->ple.n_heads * sizeof(int64_t));
    int forced[Q4_MAX_LAYERS] = {0};
    for (int l = 0; l < NL; l++)
        if (c->is_attn[l]) forced[l] = q4g_forced_qsa(g, l, pos0, S, 0);
    if (forced[0]) q4g_forced_qsa(g, 0, pos0, S, 1);  // later QSA layers are filled at the previous layer's hand-off
    const int lm_in_cb = top_ids && (last_only || S <= Q4G_LOGIT_ROWS);
    // Encode the whole chunk.
    const uint64_t base = g->evv;
    g->evv += 2 * NL;
    id<MTLCommandBuffer> cb = [g->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int l = 0; l < NL; l++) {
        Q4GL *G = &g->L[l];
        if (dumping) q4g_copy_rows(e, g, g->h, 0, hcd, g->hin, 0, hcd, hcd, S);  // hin: allocated below
        if (l == c->ple_layer) q4g_engram_enc(e, g, S), q4g_cut(g, &cb, &e, 0);
        q4g_hc_enc(e, g, &G->hca, S, g->xa, g->ia);
        q4g_cut(g, &cb, &e, 1);
        if (c->is_attn[l]) q4g_qsa_enc(e, g, l, pos0, S, forced[l]), q4g_cut(g, &cb, &e, 3);
        else q4g_gdn_enc(e, g, l, S), q4g_cut(g, &cb, &e, 2);
        q4g_inject_enc(e, g, S, g->ya, g->ia);
        q4g_hc_enc(e, g, &G->hcm, S, g->xm, g->im);
        q4g_cut(g, &cb, &e, 4);
        [e setComputePipelineState:g->p_mmf32];
        q4g_bind(e, G->router.b, G->router.off, 0), q4g_bind(e, g->xm, 0, 1), q4g_bind(e, g->rl, 0, 2);
        uint rd[2] = {(uint)c->n_experts, (uint)d};
        [e setBytes:rd length:sizeof rd atIndex:3];
        q4g_groups(e, (c->n_experts + 7) / 8, S, 256);
        if (g->pred_f && l + 1 < NL) {  // measurement: next layer's router on this layer's MoE input
            q4g_bind(e, g->L[l + 1].router.b, g->L[l + 1].router.off, 0), q4g_bind(e, g->xm, 0, 1), q4g_bind(e, g->rlp, 0, 2);
            [e setBytes:rd length:sizeof rd atIndex:3];
            q4g_groups(e, (c->n_experts + 7) / 8, S, 256);
        }
        // (Running the shared expert between the signal and the wait, to overlap the CPU's reads, made
        // decode slower: 18 vs 25 tok/s. It runs after the wait.)
        if (g->profile) {
            q4g_cut(g, &cb, &e, 5);
            q4g_handoff(g, l, pos0, S, D, forced);
        } else {
            [e endEncoding];
            [cb encodeSignalEvent:g->ev value:base + 2 * l + 1];
            [cb encodeWaitForEvent:g->ev value:base + 2 * l + 2];
            e = [cb computeCommandEncoder];
        }
        q4g_moe_shared_enc(e, g, l, S);
        q4g_cut(g, &cb, &e, 7);
        q4g_moe_enc(e, g, l, S);
        q4g_moe_combine_enc(e, g, S);
        q4g_inject_enc(e, g, S, g->ym, g->im);
        q4g_cut(g, &cb, &e, 6);
    }
    q4g_hc_enc(e, g, &g->mixer, S, g->xf, NULL);
    if (lm_in_cb) {
        const int r0 = last_only ? S - 1 : 0;
        q4g_mm(e, g, &g->lm_head, g->xf, (NSUInteger)r0 * d * 4, d, g->logits, 0, c->vocab, S - r0);
    }
    [e endEncoding];
    g->t_cpu += q4_now_s() - tc;
    [cb commit];
    g->cb_live = (__bridge_retained void *)cb;  // for q4g_release, if a hand-off dies
    // Serve the hand-offs.
    for (int l = 0; l < NL && !g->profile; l++) {
        q4g_spin(g, cb, base + 2 * l + 1);
        q4g_handoff(g, l, pos0, S, D, forced);
        g->ev.signaledValue = base + 2 * l + 2;
    }
    q4g_wait(g, cb);
    if (g->cb_live) CFRelease(g->cb_live), g->cb_live = NULL;
    if (g->profile) g->prof_t[8] += cb.GPUEndTime - cb.GPUStartTime, g->prof_n[8]++;
    if (dumping) {
        q4g_dump(D, NL - 1, "moe_out", g->ym, S, d, pos0);
        q4g_dump(D, NL - 1, "h_out", g->h, S, hcd, pos0);
        q4g_dump(D, -1, "final", g->xf, S, d, pos0);
    }
    if (top_ids) {
        tc = q4_now_s();
        if (lm_in_cb) {
            const float *lg = g->logits.contents;
            const int r0 = last_only ? S - 1 : 0;
            dispatch_apply(S - r0, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                const size_t o = last_only ? 0 : (size_t)r0 + i;
                q4g_topk_row(lg + i * c->vocab, c->vocab, TOPK, top_ids + o * TOPK, top_vals + o * TOPK, lse + o);
            });
        } else {  // lm_head, Q4G_LOGIT_ROWS positions at a time
            for (int r0 = 0; r0 < S; r0 += Q4G_LOGIT_ROWS) {
                const int nr = S - r0 < Q4G_LOGIT_ROWS ? S - r0 : Q4G_LOGIT_ROWS;
                cb = [g->queue commandBufferWithUnretainedReferences];
                e = [cb computeCommandEncoder];
                q4g_mm(e, g, &g->lm_head, g->xf, (NSUInteger)r0 * d * 4, d, g->logits, 0, c->vocab, nr);
                [e endEncoding];
                [cb commit];
                q4g_wait(g, cb);
                const float *lg = g->logits.contents;
                dispatch_apply(nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                    const size_t o = (size_t)r0 + i;
                    q4g_topk_row(lg + i * c->vocab, c->vocab, TOPK, top_ids + o * TOPK, top_vals + o * TOPK, lse + o);
                });
            }
        }
        g->t_cpu += q4_now_s() - tc;
    }
    if (g->pred_f) fwrite(g->pred, sizeof(int), (size_t)S * NL * Q4G_PRED_N, g->pred_f), fflush(g->pred_f);
    g->pos += S;
}

// Start a new sequence: clear the recurrent states (the KV caches are overwritten as positions advance).
static void q4g_reset(Q4GPU *g) {
    const Q4Config *c = &g->m->c;
    for (int l = 0; l < c->n_layers; l++)
        if (!c->is_attn[l]) {
            memset(g->L[l].conv_state.contents, 0, g->L[l].conv_state.length);
            memset(g->L[l].ssm.contents, 0, g->L[l].ssm.length);
        }
    memset(g->pstate.contents, 0, g->pstate.length);
    g->cpu.ple_prev[0] = g->cpu.ple_prev[1] = c->eos;
    g->pos = 0;
}

// Stop the keep-warm loop (it exits after its current command buffer); q4g_keep_warm restarts it.
static void q4g_keep_warm_stop(Q4GPU *g) { g->keep_warm_on = 0; }

// Opt-in: keep the GPU's clock up by running a tiny kernel back to back on a second queue, on a
// background thread, until the process exits. The engine's decode leaves the GPU idle 40 times per
// token while the CPU routes and copies experts; alone, the governor lowers the GPU clock (decode
// ~17 tok/s on an M2 Max), with this ~27 tok/s. Costs GPU power; off by default in the engine (the iOS app turns it on).
static void q4g_keep_warm(Q4GPU *g) {
    if (g->keep_warm_on) return;
    g->keep_warm_on = 1;
    id<MTLDevice> dev = g->dev;
    id<MTLComputePipelineState> p = g->p_keep_warm;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        const int iters = 20000;
        while (g->keep_warm_on) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p];
                [e setBuffer:b offset:0 atIndex:0];
                [e setBytes:&iters length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    });
}
