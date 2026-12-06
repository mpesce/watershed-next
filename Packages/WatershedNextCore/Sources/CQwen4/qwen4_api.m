// qwen4_api.m — the C interface in qwen4_api.h, over the engine headers in Engine/ (links to
// the repository's Engine/ folder). The Metal decode path only (qwen4_gpu.h); the CPU reference is
// not used.
#include "qwen4_api.h"
#include "Engine/qwen4_ref.h"
#include "Engine/qwen4_gpu.h"
#include "Engine/qwen4_tokenizer.h"
#include "Engine/qwen4_chat.h"
#include "Engine/mm_tensor_bench.h"
#include <time.h>

enum { Q4E_TOPK = 64, Q4E_IM_END = 248046, Q4E_EOT = 248044, Q4E_IM_START = 248045 };
enum { Q4E_SNAPS = 3, Q4E_SNAP_PREAMBLE = 2, Q4E_PREAMBLE_MIN = 64 };  // preamble snapshot only past 64 tokens

struct Q4Engine {
    Q4Model *m;
    Q4GPU *g;
    q4_bpe tok;
    int keep_warm;
    volatile int cancel;
    char device[128];
    // Prompt cache: snapshots of the recurrent state after snap[i].ids (QSA caches are indexed by
    // position, so rewinding them is just resetting g->pos). Snapshot 0 is taken at the end of the
    // prompt (before the generation prompt), snapshot 1 after the last generated token, so a next
    // request that repeats the previous answer exactly (an agent's tool call, say) skips re-reading it.
    // Snapshot 2 is taken at the end of the first message (system prompt and tool definitions), so a
    // new conversation with the same preamble starts from there.
    struct {
        int32_t *ids;
        int n, valid;
        uint8_t *buf;
        Q4State cpu;
    } snap[Q4E_SNAPS];
    size_t snap_size;
    int32_t *gen_ids;  // tokens fed during decode, for snapshot 1
    // Penalty bookkeeping, by token id.
    uint16_t *counts;
    uint8_t *seen;
};

static double q4e_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void q4e_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg);
}

// The recurrent state: every Gated DeltaNet layer's conv and SSM state, the engram conv state.
static size_t q4e_state_bytes(Q4GPU *g) {
    const Q4Config *c = &g->m->c;
    size_t n = g->pstate.length;
    for (int l = 0; l < c->n_layers; l++)
        if (!c->is_attn[l]) n += g->L[l].conv_state.length + g->L[l].ssm.length;
    return n;
}

static void q4e_state_copy(Q4Engine *e, int which, int save) {
    Q4GPU *g = e->g;
    const Q4Config *c = &g->m->c;
    uint8_t *p = e->snap[which].buf;
#define CP(buf)                                                         \
    do {                                                                \
        if (save) memcpy(p, (buf).contents, (buf).length);              \
        else memcpy((buf).contents, p, (buf).length);                   \
        p += (buf).length;                                              \
    } while (0)
    for (int l = 0; l < c->n_layers; l++)
        if (!c->is_attn[l]) {
            CP(g->L[l].conv_state);
            CP(g->L[l].ssm);
        }
    CP(g->pstate);
#undef CP
    if (save) e->snap[which].cpu = g->cpu;
    else g->cpu = e->snap[which].cpu;
}

// Headroom kept free beyond what the engine allocates, as the automatic expert pool keeps (-expert_pool_mb).
enum { Q4E_HEADROOM_MB = 1000 };

static void q4e_group_digits(char *out, size_t len, long v) {  // 32768 -> "32,768"
    char tmp[32];
    const int n = snprintf(tmp, sizeof tmp, "%ld", v);
    size_t j = 0;
    for (int i = 0; i < n && j + 2 < len; i++) {
        if (i > 0 && (n - i) % 3 == 0) out[j++] = ',';
        out[j++] = tmp[i];
    }
    out[j] = 0;
}

// iOS terminates an app that goes past its memory limit, with no chance to say why, and q4g_init zero-fills
// every buffer as it allocates it. So before allocating, estimate what loading needs for this context and
// refuse with a message if this device does not let the app have it. Called after q4_load.
static void q4e_check_memory(const Q4Model *m, const Q4EngineOptions *o) {
#if TARGET_OS_IPHONE
    const Q4Config *c = &m->c;
    const int smax = o->chunk < 2048 ? o->chunk : 2048;
    size_t grows = 0, state = 0;
    const double bufs = q4g_plan_bytes(c, o->context, smax, o->kv_half, &grows, &state);
    const double experts = q4g_min_expert_bytes(m, smax, o->expert_pool_mb);
    const double own = (double)Q4E_SNAPS * (state + (size_t)o->context * 4) + (double)o->context * 4 + (double)c->vocab * 3;
    const double head = (o->expert_pool_mb < 0 ? -(double)o->expert_pool_mb : Q4E_HEADROOM_MB) * 1e6;
    const double need = bufs + experts + own + head, avail = (double)os_proc_available_memory();
    fprintf(stderr, "qwen4: memory for %d positions: buffers %.2f GB (%.2f GB grow with the context), experts %.2f GB, "
                    "snapshots %.2f GB, headroom %.2f GB: %.2f GB needed, %.2f GB available (device RAM %.2f GB)\n",
            o->context, bufs / 1e9, grows / 1e9, experts / 1e9, own / 1e9, head / 1e9, need / 1e9, avail / 1e9,
            NSProcessInfo.processInfo.physicalMemory / 1e9);
    if (avail > 0 && need > avail) {
        char ctx[32];
        q4e_group_digits(ctx, sizeof ctx, o->context);
        q4_die("Not enough memory on this device. Loading with a %s-token context needs about %.1f GB, and only "
               "%.1f GB is available to this app.", ctx, need / 1e9, avail / 1e9);
    }
#else
    (void)m, (void)o;
#endif
}

Q4Engine *q4e_load(const Q4EngineOptions *o, char *err, size_t errlen) {
    if (!o || !o->model_dir || !o->shader_path) {
        q4e_err(err, errlen, "model_dir and shader_path are required");
        return NULL;
    }
    if (o->context < 64 || o->chunk < 1) {
        q4e_err(err, errlen, "context and chunk must be positive");
        return NULL;
    }
    Q4Engine *volatile e = q4_alloc(sizeof(Q4Engine));
    jmp_buf jb;
    if (setjmp(jb)) {  // q4_die during loading; what was allocated so far is leaked
        q4_die_jmp = NULL;
        q4e_err(err, errlen, q4_die_msg);
        return NULL;
    }
    q4_die_jmp = &jb;
    @autoreleasepool {
        char path[2048];
        q4_map_whole_files = !o->map_tensors_only;
        q4g_pool_mb = o->expert_pool_mb, q4g_io_threads = o->io_threads, q4g_kv_half = o->kv_half;
        q4g_snapshots = Q4E_SNAPS;  // allocated below; the automatic pool leaves room for them
        snprintf(path, sizeof path, "%s/tokenizer.json", o->model_dir);
        if (q4_bpe_load(&e->tok, path, q4_die_msg, sizeof q4_die_msg) != 0) q4_die("%s", q4_die_msg);
        e->m = q4_alloc(sizeof(Q4Model));
        q4_load(e->m, o->model_dir);
        q4e_check_memory(e->m, o);
        e->g = q4_alloc(sizeof(Q4GPU));
        q4g_init(e->g, e->m, o->shader_path, o->context, o->chunk < 2048 ? o->chunk : 2048);
        e->g->mmap_reads = !o->pread_only && !o->map_tensors_only;
        e->keep_warm = o->keep_warm;
        e->g->profile = o->profile;
        snprintf(e->device, sizeof e->device, "%s", e->g->dev.name.UTF8String);
        e->snap_size = q4e_state_bytes(e->g);
        for (int i = 0; i < Q4E_SNAPS; i++) {
            e->snap[i].buf = q4_alloc(e->snap_size);
            e->snap[i].ids = q4_alloc((size_t)o->context * sizeof(int32_t));
        }
        e->gen_ids = q4_alloc((size_t)o->context * sizeof(int32_t));
        e->counts = q4_alloc((size_t)e->m->c.vocab * sizeof(uint16_t));
        e->seen = q4_alloc((size_t)e->m->c.vocab);
    }
    q4_die_jmp = NULL;
    return e;
}

int q4e_context(const Q4Engine *e) { return e->g->cap; }
const char *q4e_device_name(const Q4Engine *e) { return e->device; }
uint64_t q4e_gpu_allocated_bytes(const Q4Engine *e) { return e->g->dev.currentAllocatedSize; }
int32_t q4e_im_start_id(const Q4Engine *e) { (void)e; return Q4E_IM_START; }
void q4e_cancel(Q4Engine *e) { e->cancel = 1; }
void q4e_bench_matmul(const char *shader_path) {
    static char report[16384];
    q4b_bench_matmul(shader_path, report, sizeof report);
    fputs(report, stderr);
}

void q4e_clear_cache(Q4Engine *e) {
    for (int i = 0; i < Q4E_SNAPS; i++) e->snap[i].valid = 0;
}

// Saves the current state as snapshot `which`, taken after ids[0, n).
static void q4e_snap_save(Q4Engine *e, int which, const int32_t *ids, int n) {
    q4e_state_copy(e, which, 1);
    memcpy(e->snap[which].ids, ids, (size_t)n * 4);
    e->snap[which].n = n;
    e->snap[which].valid = 1;
}

int q4e_encode_chat(Q4Engine *e, const char *chat_json, int32_t *out, int max, char *err, size_t errlen) {
    @autoreleasepool {
        NSData *d = [NSData dataWithBytes:chat_json length:strlen(chat_json)];
        NSDictionary *j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        if (![j isKindOfClass:[NSDictionary class]]) {
            q4e_err(err, errlen, "chat: not a JSON object");
            return -1;
        }
        id eff = j[@"effort"];
        const char *effort = [eff isKindOfClass:[NSString class]] ? [eff UTF8String] : NULL;
        NSArray *msgs = j[@"messages"];
        NSArray *tools = j[@"tools_json"] ?: @[];
        if (![msgs isKindOfClass:[NSArray class]] || ![tools isKindOfClass:[NSArray class]]) {
            q4e_err(err, errlen, "chat: messages and tools_json must be arrays");
            return -1;
        }
        // The C strings below point into autoreleased NSStrings, alive until the pool drains.
        Q4Msg *M = calloc(msgs.count + 1, sizeof(Q4Msg));
        const char **T = calloc(tools.count + 1, sizeof(char *));
        NSMutableArray *blocks = [NSMutableArray array];  // owns the per-message call/arg arrays
        for (NSUInteger t = 0; t < tools.count; t++) T[t] = [[tools[t] description] UTF8String];
        int bad = 0;
        for (NSUInteger i = 0; i < msgs.count && !bad; i++) {
            NSDictionary *m = msgs[i];
            if (![m isKindOfClass:[NSDictionary class]] || ![m[@"role"] isKindOfClass:[NSString class]]) {
                bad = 1;
                break;
            }
            id content = m[@"content"], reasoning = m[@"reasoning"];
            M[i].role = [m[@"role"] UTF8String];
            M[i].content = [content isKindOfClass:[NSString class]] ? [content UTF8String] : NULL;
            M[i].reasoning = [reasoning isKindOfClass:[NSString class]] ? [reasoning UTF8String] : NULL;
            NSArray *calls = [m[@"tool_calls"] isKindOfClass:[NSArray class]] ? m[@"tool_calls"] : @[];
            NSMutableData *cd = [NSMutableData dataWithLength:(calls.count + 1) * sizeof(Q4ToolCall)];
            [blocks addObject:cd];
            Q4ToolCall *C = cd.mutableBytes;
            for (NSUInteger k = 0; k < calls.count; k++) {
                NSArray *args = [calls[k][@"arguments"] isKindOfClass:[NSArray class]] ? calls[k][@"arguments"] : @[];
                NSMutableData *ad = [NSMutableData dataWithLength:(args.count + 1) * sizeof(Q4Arg)];
                [blocks addObject:ad];
                Q4Arg *A = ad.mutableBytes;
                for (NSUInteger a = 0; a < args.count; a++)
                    A[a] = (Q4Arg){[[args[a][0] description] UTF8String], [[args[a][1] description] UTF8String]};
                C[k] = (Q4ToolCall){[[calls[k][@"name"] description] UTF8String], (int)args.count, A};
            }
            M[i].n_calls = (int)calls.count;
            M[i].calls = C;
        }
        int n = -1;
        if (bad) {
            q4e_err(err, errlen, "chat: each message needs a string role");
        } else {
            id gp = j[@"generation_prompt"];
            uint32_t *u = malloc((size_t)max * sizeof(uint32_t));
            n = q4_chat_encode(&e->tok, effort, M, (int)msgs.count, T, (int)tools.count, gp ? [gp boolValue] : 1, u, max);
            if (n < 0) q4e_err(err, errlen, "chat: unknown role, or the prompt is longer than the context");
            for (int i = 0; i < n; i++) out[i] = (int32_t)u[i];
            free(u);
        }
        free(M);
        free(T);
        return n;
    }
}

// Sample from the top-k logits after penalties: greedy at temperature <= 0, else
// softmax(logit / T) over the top_k candidates, then min_p, then the top_p nucleus.
static int q4e_sample(Q4Engine *e, const int *ids, const float *vals, int k, const Q4Sampling *s, uint64_t *rng) {
    float l[Q4E_TOPK];
    int id[Q4E_TOPK];
    if (k > Q4E_TOPK) k = Q4E_TOPK;
    for (int i = 0; i < k; i++) {
        float v = vals[i];
        const int t = ids[i];
        if (s->repetition_penalty > 0 && s->repetition_penalty != 1 && e->seen[t])
            v = v > 0 ? v / s->repetition_penalty : v * s->repetition_penalty;
        if (e->counts[t]) v -= s->presence_penalty + s->frequency_penalty * e->counts[t];
        l[i] = v, id[i] = t;
    }
    for (int i = 1; i < k; i++)  // sort descending (penalties can reorder)
        for (int j = i; j > 0 && l[j] > l[j - 1]; j--) {
            float tv = l[j]; l[j] = l[j - 1]; l[j - 1] = tv;
            int ti = id[j]; id[j] = id[j - 1]; id[j - 1] = ti;
        }
    if (s->temperature <= 0) return id[0];
    int kk = s->top_k > 0 && s->top_k < k ? s->top_k : k;
    double p[Q4E_TOPK], sum = 0;
    for (int i = 0; i < kk; i++) sum += (p[i] = exp((l[i] - l[0]) / s->temperature));
    if (s->min_p > 0)
        for (int i = 1; i < kk; i++)
            if (p[i] < s->min_p * p[0]) { kk = i; break; }
    double tot = 0;
    for (int i = 0; i < kk; i++) tot += p[i];
    if (s->top_p > 0 && s->top_p < 1) {
        double acc = 0;
        for (int i = 0; i < kk; i++) {
            acc += p[i] / tot;
            if (acc >= s->top_p) { kk = i + 1; break; }
        }
        tot = 0;
        for (int i = 0; i < kk; i++) tot += p[i];
    }
    *rng ^= *rng >> 12, *rng ^= *rng << 25, *rng ^= *rng >> 27;
    double u = (double)((*rng * 2685821657736338717ull) >> 11) / 9007199254740992.0 * tot;
    for (int i = 0; i < kk; i++) {
        u -= p[i];
        if (u <= 0) return id[i];
    }
    return id[kk - 1];
}

// Runs ids[0..n) through the model in chunks; the last chunk's last position gives the logits
// when ti != NULL. Returns 0, or 1 if cancelled between chunks.
// Where the time went, per token, to stderr (the devicectl console on iOS; the log on a Mac). The same
// figures as qwen4_cli's q4_gpu_stats. Resets the counters; tokens == 0 only resets them.
static void q4e_stats(Q4GPU *g, const char *what, int tokens) {
    if (tokens > 0) {
        fprintf(stderr, "[engine] %s, %d tokens, per token: commit-to-completion %.2f ms (GPU busy %.2f ms, %.1f command buffers), "
                        "expert I/O %.2f ms (%.1f MB), other CPU %.2f ms\n",
                what, tokens, 1e3 * g->t_gpu / tokens, 1e3 * g->t_busy / tokens, (double)g->n_cb / tokens,
                1e3 * g->t_io / tokens, g->io_bytes / 1e6 / tokens, 1e3 * g->t_cpu / tokens);
        if (g->io_hit + g->io_miss)
            fprintf(stderr, "[engine]   expert bytes: %.1f%% copied from resident pages, %.1f%% read with pread (%.1f MB per token)\n",
                    100.0 * g->io_hit / (g->io_hit + g->io_miss), 100.0 * g->io_miss / (g->io_hit + g->io_miss),
                    g->io_miss / 1e6 / tokens);
        {  // mapped weights still resident (under memory pressure iOS can drop these clean pages)
            const Q4Store *st = &g->m->st;
            uint64_t res = 0, tot = 0;
            for (int i = 0; i < st->nreg; i++) {
                const uintptr_t a = (uintptr_t)st->reg[i].base & ~(uintptr_t)(q4g_page - 1);
                const size_t len = ((uintptr_t)st->reg[i].base + st->reg[i].len - a + q4g_page - 1) & ~(q4g_page - 1);
                const size_t np = len / q4g_page;
                char *vec = malloc(np);
                if (vec && !mincore((void *)a, len, vec))
                    for (size_t j = 0; j < np; j++) res += (vec[j] & MINCORE_INCORE) ? q4g_page : 0;
                tot += len;
                free(vec);
            }
            if (tot)
                fprintf(stderr, "[engine]   mapped weights resident: %.1f%% of %.2f GB\n", 100.0 * res / tot, tot / 1e9);
        }
        if (g->pool_n)
            fprintf(stderr, "[engine]   expert pool (%d experts, %.0f MB): %.1f%% of expert bytes used in place, %s\n", g->pool_n,
                    g->pool_n * (double)g->slot / 1e6, 100.0 * g->pool_hit_bytes / fmax(1, g->io_bytes),
                    q4g_pool_nocache ? "misses read uncached" : "misses read through the page cache");
        uint64_t nr = 0;
        for (int i = 0; i < 24; i++) nr += g->lat_hist[i];
        if (nr) {
            fprintf(stderr, "[engine]   expert read latency (one projection), %llu reads:", (unsigned long long)nr);
            for (int i = 0; i < 24; i++)
                if (g->lat_hist[i]) fprintf(stderr, " [%u-%u us) %.1f%%", i ? 2u << (i - 1) : 0u, 2u << i, 100.0 * g->lat_hist[i] / nr);
            fprintf(stderr, "\n");
        }
        if (g->profile) {
            double tot = 0;
            for (int k = 0; k < 9; k++) tot += g->prof_t[k];
            fprintf(stderr, "[engine]   GPU time by component (profile mode), total %.2f ms:", 1e3 * tot / tokens);
            for (int k = 0; k < 9; k++)
                if (g->prof_n[k]) fprintf(stderr, " %s %.2f", q4g_prof_names[k], 1e3 * g->prof_t[k] / tokens);
            fprintf(stderr, "\n");
        }
    }
    g->io_hit = g->io_miss = 0, g->pool_hit_bytes = 0;
    memset(g->lat_hist, 0, sizeof g->lat_hist);
    memset(g->prof_t, 0, sizeof g->prof_t), memset(g->prof_n, 0, sizeof g->prof_n);
    g->t_gpu = g->t_busy = g->t_io = g->t_cpu = 0, g->n_cb = 0, g->io_bytes = 0;
}

static int q4e_feed(Q4Engine *e, const int32_t *ids, int n, int *ti, float *tv, float *tl) {
    Q4GPU *g = e->g;
    int buf[2048];
    for (int t0 = 0; t0 < n; t0 += g->smax) {
        if (e->cancel) return 1;
        const int len = n - t0 < g->smax ? n - t0 : g->smax;
        for (int i = 0; i < len; i++) buf[i] = ids[t0 + i];
        const int last = t0 + len == n && ti;
        @autoreleasepool {
            q4g_forward(g, buf, len, NULL, Q4E_TOPK, last ? ti : NULL, last ? tv : NULL, last ? tl : NULL, 1);
        }
    }
    return 0;
}

int q4e_generate(Q4Engine *e, const int32_t *ids, int n, int split, const Q4Sampling *s, Q4TokenCallback cb,
                 void *ctx, Q4GenStats *stats, char *err, size_t errlen) {
    Q4GPU *g = e->g;
    Q4GenStats st = {0};
    st.prompt_tokens = n;
    if (n < 1 || n >= g->cap) {
        q4e_err(err, errlen, "prompt is empty or does not fit in the context");
        return -1;
    }
    if (split < 0 || split >= n) split = n - 1;
    e->cancel = 0;
    jmp_buf jb;
    if (setjmp(jb)) {
        q4_die_jmp = NULL;
        q4g_release(g);     // a chunk's command buffer may be waiting on a hand-off that never came
        q4g_pool_clear(g);  // a pooled slot may hold a partial read
        q4e_clear_cache(e);
        if (e->keep_warm) q4g_keep_warm_stop(g);
        q4e_err(err, errlen, q4_die_msg);
        return -1;
    }
    q4_die_jmp = &jb;
    if (e->keep_warm) q4g_keep_warm(g);
    q4e_stats(g, NULL, 0);
    const double t0 = q4e_now();

    // Prompt cache: restore the longest snapshot this prompt extends, else start over.
    int start = 0, from = -1;
    int match[Q4E_SNAPS] = {0};
    for (int i = 0; i < Q4E_SNAPS && s->use_cache; i++) {
        match[i] = e->snap[i].valid && e->snap[i].n <= split && !memcmp(ids, e->snap[i].ids, (size_t)e->snap[i].n * 4);
        if (match[i] && e->snap[i].n > start) start = e->snap[i].n, from = i;
    }
    if (from >= 0) {
        q4e_state_copy(e, from, 0);
        g->pos = start;
    } else {
        q4g_reset(g);
    }
    // Prefill and decode overwrite the QSA caches from `start` on. A snapshot stays usable only if this
    // prompt extends it and it ends by `start`, so the cache positions before it are left as they were.
    for (int i = 0; i < Q4E_SNAPS; i++) e->snap[i].valid = match[i] && e->snap[i].n <= start;
    st.cached_tokens = start;
    // The preamble: up to and including the first <|im_end|>, if long enough to be worth a snapshot and
    // followed by another whole message (a first turn with only a user message gains nothing from it).
    int pre = 0, ends = 0;
    for (int i = 0; i < split && ends < 2; i++)
        if (ids[i] == Q4E_IM_END && ++ends == 1) pre = i + 1;
    if (ends < 2) pre = 0;
    const int snap_pre = s->use_cache && pre > start && pre < split && pre >= Q4E_PREAMBLE_MIN;
    int ti[Q4E_TOPK];
    float tv[Q4E_TOPK], tl;
    int cancelled = 0, at = start;
    if (snap_pre) {
        cancelled = q4e_feed(e, ids + at, pre - at, NULL, NULL, NULL);
        if (!cancelled) q4e_snap_save(e, Q4E_SNAP_PREAMBLE, ids, pre);
        at = pre;
    }
    if (!cancelled) cancelled = q4e_feed(e, ids + at, split - at, NULL, NULL, NULL);
    if (!cancelled && s->use_cache && split > 0) q4e_snap_save(e, 0, ids, split);
    if (!cancelled) cancelled = q4e_feed(e, ids + split, n - split, ti, tv, &tl);
    st.prompt_seconds = q4e_now() - t0;
    q4e_stats(g, "prefill", n - start);
    int decode_steps = 0;

    // Decode.
    const double tg = q4e_now();
    st.finish = cancelled ? Q4_FINISH_CANCELLED : Q4_FINISH_LENGTH;
    if (!cancelled) {
        memset(e->counts, 0, (size_t)e->m->c.vocab * sizeof(uint16_t));
        memset(e->seen, 0, (size_t)e->m->c.vocab);
        if (s->repetition_penalty > 0 && s->repetition_penalty != 1)
            for (int i = 0; i < n; i++)
                if (ids[i] >= 0 && ids[i] < e->m->c.vocab) e->seen[ids[i]] = 1;
        uint64_t rng = s->seed * 0x9E3779B97F4A7C15ull + 1;
        const int maxt = s->max_tokens < g->cap - n ? s->max_tokens : g->cap - n;
        char bytes[512];
        for (int k = 0; k < maxt; k++) {
            if (e->cancel) { st.finish = Q4_FINISH_CANCELLED; break; }
            const int next = q4e_sample(e, ti, tv, Q4E_TOPK, s, &rng);
            if (next == Q4E_IM_END || next == Q4E_EOT) { st.finish = Q4_FINISH_STOP; break; }
            st.completion_tokens++;
            if (e->counts[next] < UINT16_MAX) e->counts[next]++;
            e->seen[next] = 1;
            const int nb = q4_detok_bytes(&e->tok, (uint32_t)next, bytes, (int)sizeof bytes);
            if (cb && cb(ctx, next, bytes, nb)) { st.finish = Q4_FINISH_CALLBACK; break; }
            if (k + 1 < maxt && g->pos < g->cap) {
                int one = next;
                @autoreleasepool {
                    q4g_forward(g, &one, 1, NULL, Q4E_TOPK, ti, tv, &tl, 1);
                }
                e->gen_ids[decode_steps++] = next;
            }
        }
        if (s->use_cache && st.finish != Q4_FINISH_CANCELLED && g->pos == n + decode_steps) {
            memmove(e->gen_ids + n, e->gen_ids, (size_t)decode_steps * 4);  // after the last token fed:
            memcpy(e->gen_ids, ids, (size_t)n * 4);                         // prompt + answer so far
            q4e_snap_save(e, 1, e->gen_ids, n + decode_steps);
        }
    }
    st.generation_seconds = q4e_now() - tg;
    q4e_stats(g, "decode", decode_steps);
    if (e->keep_warm) q4g_keep_warm_stop(g);
    q4_die_jmp = NULL;
    if (stats) *stats = st;
    return 0;
}
