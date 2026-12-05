// qwen4_cli.m — driver for the Qwen4 CPU reference forward pass (qwen4_ref.h).
//
//   qwen4_ref --model DIR --prompt P.json [--positions META.json] [--dump DIR] [--chunk N]
//             [--greedy N] [--greedy-out FILE] [--layers N] [--verify-reads]
//
// P.json: {"name": ..., "ids": [...]} (oracle/prompts.py). With --dump, writes the parity dump that
// oracle/compare.py reads, at the positions listed in META.json (the oracle's meta.json), or at every
// position. With --greedy N, decodes N tokens greedily after the prompt (no stop on EOS, like the
// oracle) and writes {"generated": [...]} to --greedy-out.
#include "qwen4_ref.h"
#include "qwen4_gpu.h"
#include "qwen4_tokenizer.h"
#include "qwen4_chat.h"
#include <time.h>

// Chat file: {"effort": "low" | null, "messages": [{"role", "content", "reasoning",
// "tool_calls": [{"name", "arguments": [[key, value_text], ...]}]}], "tools_json": ["..."],
// "generation_prompt": true}. Tools and argument values arrive pre-serialised (json.dumps form).
static int q4_chat_file_ids(const q4_bpe *tok, const char *file, uint32_t *out, int max) {
    NSData *d = [NSData dataWithContentsOfFile:@(file)];
    if (!d) q4_die("cannot read %s", file);
    NSDictionary *j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if (![j isKindOfClass:[NSDictionary class]]) q4_die("%s: not a JSON object", file);
    id eff = j[@"effort"];
    const char *effort = [eff isKindOfClass:[NSString class]] ? [eff UTF8String] : NULL;
    NSArray *msgs = j[@"messages"];
    NSArray *tools = j[@"tools_json"] ?: @[];
    Q4Msg *M = q4_alloc((msgs.count + 1) * sizeof(Q4Msg));
    const char **T = q4_alloc((tools.count + 1) * sizeof(char *));
    for (NSUInteger t = 0; t < tools.count; t++) T[t] = [tools[t] UTF8String];
    for (NSUInteger i = 0; i < msgs.count; i++) {
        NSDictionary *m = msgs[i];
        id content = m[@"content"], reasoning = m[@"reasoning"];
        M[i].role = [m[@"role"] UTF8String];
        M[i].content = [content isKindOfClass:[NSString class]] ? [content UTF8String] : NULL;
        M[i].reasoning = [reasoning isKindOfClass:[NSString class]] ? [reasoning UTF8String] : NULL;
        NSArray *calls = m[@"tool_calls"] ?: @[];
        Q4ToolCall *C = q4_alloc((calls.count + 1) * sizeof(Q4ToolCall));
        for (NSUInteger k = 0; k < calls.count; k++) {
            NSArray *args = calls[k][@"arguments"] ?: @[];
            Q4Arg *A = q4_alloc((args.count + 1) * sizeof(Q4Arg));
            for (NSUInteger a = 0; a < args.count; a++) A[a] = (Q4Arg){[args[a][0] UTF8String], [args[a][1] UTF8String]};
            C[k] = (Q4ToolCall){[calls[k][@"name"] UTF8String], (int)args.count, A};
        }
        M[i].n_calls = (int)calls.count;
        M[i].calls = C;
    }
    id gp = j[@"generation_prompt"];
    int n = q4_chat_encode(tok, effort, M, (int)msgs.count, T, (int)tools.count, gp ? [gp boolValue] : 1, out, max);
    if (n < 0) q4_die("%s: chat encoding failed (unknown role or too long)", file);
    return n;
}

// Loop detector: the smallest period p <= 128 such that the last max(48, 3p) tokens repeat with
// period p (at least three repeats and 48 tokens); 0 if none.
static int q4_loop_period(const int *ids, int n) {
    for (int p = 1; p <= 128; p++) {
        const int span = 3 * p < 48 ? 48 : 3 * p;
        if (span > n) break;
        int ok = 1;
        for (int i = n - span; i < n - p && ok; i++) ok = ids[i] == ids[i + p];
        if (ok) return p;
    }
    return 0;
}

// Sample from the top-k logits: greedy at temp <= 0, else softmax(logit / temp) restricted to the
// top-p nucleus. xorshift64* random state.
static int q4_sample(const int *ids, const float *vals, int k, float temp, float top_p, uint64_t *rng) {
    if (temp <= 0) return ids[0];
    double p[64], sum = 0;
    if (k > 64) k = 64;
    for (int i = 0; i < k; i++) sum += (p[i] = exp((vals[i] - vals[0]) / temp));
    double acc = 0;
    int kk = k;
    for (int i = 0; i < k; i++) {
        acc += p[i] / sum;
        if (acc >= top_p) { kk = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < kk; i++) tot += p[i];
    *rng ^= *rng >> 12, *rng ^= *rng << 25, *rng ^= *rng >> 27;
    double u = (double)((*rng * 2685821657736338717ull) >> 11) / 9007199254740992.0 * tot;
    for (int i = 0; i < kk; i++) {
        u -= p[i];
        if (u <= 0) return ids[i];
    }
    return ids[kk - 1];
}

// Write the complete UTF-8 prefix of buf[0..*n) to f; keep an incomplete tail.
static void q4_stream_utf8(FILE *f, char *buf, int *n) {
    int end = *n, i = *n - 1, back = 0;
    while (i >= 0 && back < 4 && ((uint8_t)buf[i] & 0xC0) == 0x80) i--, back++;
    if (i >= 0) {
        uint8_t c = buf[i];
        int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (*n - i < need) end = i;
    }
    fwrite(buf, 1, end, f);
    fflush(f);
    memmove(buf, buf + end, *n - end);
    *n -= end;
}

static double q4_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// The forward pass: the CPU reference, or with --gpu the Metal decode path one token at a time.
static Q4GPU *q4_gpu = NULL;
static int q4_last_only = 0;  // prefill computes the logits of the last position only (time to first token)

static void q4_run(Q4Model *m, Q4State *st, const int *ids, int S, Q4Dump *D, int TOPK, int *top_ids, float *top_vals,
                   float *lse) {
    if (!q4_gpu) {
        q4_forward(m, st, ids, S, D, TOPK, top_ids, top_vals, lse);
        return;
    }
    for (int t0 = 0; t0 < S; t0 += q4_gpu->smax) {
        const int len = S - t0 < q4_gpu->smax ? S - t0 : q4_gpu->smax;
        if (q4_last_only && top_ids) {  // only the chunk holding the last position, into that position's row
            const int last = t0 + len == S;
            q4g_forward(q4_gpu, ids + t0, len, D, TOPK, last ? top_ids + (size_t)(S - 1) * TOPK : NULL,
                        last ? top_vals + (size_t)(S - 1) * TOPK : NULL, last ? lse + S - 1 : NULL, 1);
        } else {
            q4g_forward(q4_gpu, ids + t0, len, D, TOPK, top_ids ? top_ids + (size_t)t0 * TOPK : NULL,
                        top_vals ? top_vals + (size_t)t0 * TOPK : NULL, lse ? lse + t0 : NULL, 0);
        }
    }
    st->pos += S;
}

static void q4_gpu_stats(const char *what, int tokens) {
    if (!q4_gpu || !tokens) return;
    Q4GPU *g = q4_gpu;
    fprintf(stderr, "  GPU path, %s, per token: commit-to-completion %.2f ms (GPU busy %.2f ms, %.1f command buffers), "
                    "expert I/O %.2f ms (%.1f MB), other CPU %.2f ms\n",
            what, 1e3 * g->t_gpu / tokens, 1e3 * g->t_busy / tokens, (double)g->n_cb / tokens, 1e3 * g->t_io / tokens,
            g->io_bytes / 1e6 / tokens, 1e3 * g->t_cpu / tokens);
    if (g->io_hit + g->io_miss)
        fprintf(stderr, "  expert bytes: %.1f%% from resident pages (copied from the mapping), %.1f%% read with pread (%.1f MB per token)\n",
                100.0 * g->io_hit / (g->io_hit + g->io_miss), 100.0 * g->io_miss / (g->io_hit + g->io_miss), g->io_miss / 1e6 / tokens);
    if (g->pool_n)
        fprintf(stderr, "  expert pool (%d experts, %.0f MB): %.1f%% of expert bytes used in place, %s\n", g->pool_n,
                g->pool_n * (double)g->slot / 1e6, 100.0 * g->pool_hit_bytes / fmax(1, g->io_bytes),
                q4g_pool_nocache ? "misses read uncached" : "misses read through the page cache");
    g->io_hit = g->io_miss = 0, g->pool_hit_bytes = 0;
    uint64_t nr = 0;
    for (int i = 0; i < 24; i++) nr += g->lat_hist[i];
    if (nr) {
        fprintf(stderr, "  expert read latency (one projection: weights, scales, biases), %llu reads:", (unsigned long long)nr);
        for (int i = 0; i < 24; i++)
            if (g->lat_hist[i]) fprintf(stderr, " [%u-%u us) %.1f%%", i ? 2u << (i - 1) : 0u, 2u << i, 100.0 * g->lat_hist[i] / nr);
        fprintf(stderr, "\n");
        memset(g->lat_hist, 0, sizeof g->lat_hist);
    }
    if (g->profile) {
        double tot = 0;
        for (int k = 0; k < 9; k++) tot += g->prof_t[k];
        fprintf(stderr, "  GPU time per token by component (profile mode: one command buffer each), total %.2f ms:\n", 1e3 * tot / tokens);
        for (int k = 0; k < 9; k++)
            if (g->prof_n[k]) fprintf(stderr, "    %-16s %6.2f ms\n", q4g_prof_names[k], 1e3 * g->prof_t[k] / tokens);
        memset(g->prof_t, 0, sizeof g->prof_t), memset(g->prof_n, 0, sizeof g->prof_n);
    }
    g->t_gpu = g->t_busy = g->t_io = g->t_cpu = 0, g->n_cb = 0, g->io_bytes = 0;
}

#include <mach/mach.h>

static void q4_mem_report(void) {
    task_vm_info_data_t vi;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &cnt) == KERN_SUCCESS)
        fprintf(stderr, "memory: phys_footprint %.1f MB, peak %.1f MB; resident %.1f MB\n", vi.phys_footprint / 1e6,
                vi.ledger_phys_footprint_peak / 1e6, vi.resident_size / 1e6);
}

static NSArray *q4_json_list(const char *file, NSString *key) {
    NSData *d = [NSData dataWithContentsOfFile:@(file)];
    if (!d) q4_die("cannot read %s", file);
    NSDictionary *j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    NSArray *a = j[key];
    if (![a isKindOfClass:[NSArray class]]) q4_die("%s has no list \"%s\"", file, key.UTF8String);
    return a;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *model = NULL, *prompt = NULL, *positions = NULL, *dump = NULL, *greedy_out = NULL, *engram_rows = NULL, *force_router = NULL, *force_qsa = NULL;
        const char *chat = NULL, *gen_out = NULL;
        int chunk = 512, greedy = 0, layers = 0, generate = 0, print_ids = 0, loop_stop = 1, gpu = 0;
        const char *shaders = NULL, *router_out = NULL;
        int pread_only = 0, duration = 0, no_gemm = 0, attn_per_head = 0, keep_warm = 0;
        float temp = 0, top_p = 1;
        uint64_t seed = 1;
        for (int i = 1; i < argc; i++) {
            const char *a = argv[i];
            const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(name) (!strcmp(a, name) && v && (i++, 1))
            if (ARG("--model")) model = v;
            else if (ARG("--prompt")) prompt = v;
            else if (ARG("--positions")) positions = v;
            else if (ARG("--dump")) dump = v;
            else if (ARG("--chunk")) chunk = atoi(v);
            else if (ARG("--greedy")) greedy = atoi(v);
            else if (ARG("--greedy-out")) greedy_out = v;
            else if (ARG("--layers")) layers = atoi(v);
            else if (ARG("--engram-rows")) engram_rows = v;
            else if (ARG("--force-router")) force_router = v;
            else if (ARG("--force-qsa")) force_qsa = v;
            else if (ARG("--chat")) chat = v;
            else if (ARG("--generate")) generate = atoi(v);
            else if (ARG("--gen-out")) gen_out = v;
            else if (ARG("--temp")) temp = atof(v);
            else if (ARG("--top-p")) top_p = atof(v);
            else if (ARG("--seed")) seed = strtoull(v, NULL, 10);
            else if (!strcmp(a, "--print-ids")) print_ids = 1;
            else if (ARG("--loop-check")) {  // test hook: {"sequences": [[ids...], ...]} -> one period per line
                NSArray *seqs = q4_json_list(v, @"sequences");
                for (NSArray *q in seqs) {
                    int *x = q4_alloc((q.count + 1) * sizeof(int));
                    for (NSUInteger k = 0; k < q.count; k++) x[k] = [q[k] intValue];
                    printf("%d\n", q4_loop_period(x, (int)q.count));
                    free(x);
                }
                return 0;
            }
            else if (!strcmp(a, "--no-loop-stop")) loop_stop = 0;
            else if (!strcmp(a, "--gpu")) gpu = 1;
            else if (!strcmp(a, "--profile")) gpu = 2;
            else if (!strcmp(a, "--pread-only")) pread_only = 1;
            else if (!strcmp(a, "--map-tensors")) q4_map_whole_files = 0, pread_only = 1;  // as on iOS
            else if (!strcmp(a, "--no-gemm")) no_gemm = 1;
            else if (!strcmp(a, "--attn-per-head")) attn_per_head = 1;
            else if (!strcmp(a, "--keep-warm")) keep_warm = 1;
            else if (!strcmp(a, "--ttft")) q4_last_only = 1;
            else if (ARG("--router-out")) router_out = v;
            else if (ARG("--duration")) duration = atoi(v);
            else if (ARG("--shaders")) shaders = v;
            else if (!strcmp(a, "--verify-reads")) q4_verify_reads = 1;
            else q4_die("unknown or incomplete argument %s", a);
#undef ARG
        }
        if (!model || (!prompt && !chat)) q4_die("usage: qwen4_ref --model DIR (--prompt P.json | --chat C.json) [--dump DIR] ...");
        if (chunk < 1) q4_die("--chunk must be positive");

        q4_bpe tok = {0};
        const int need_tok = chat || generate;
        if (need_tok) {
            char tp_[1024], terr[512];
            snprintf(tp_, sizeof tp_, "%s/tokenizer.json", model);
            if (q4_bpe_load(&tok, tp_, terr, sizeof terr) != 0) q4_die("%s", terr);
        }
        int n;
        int *ids;
        if (chat) {
            const int cap = 1 << 20;
            uint32_t *u = q4_alloc(cap * sizeof(uint32_t));
            n = q4_chat_file_ids(&tok, chat, u, cap);
            ids = q4_alloc((n + greedy + generate + 1) * sizeof(int));
            for (int i = 0; i < n; i++) ids[i] = (int)u[i];
            free(u);
        } else {
            NSArray *ida = q4_json_list(prompt, @"ids");
            n = (int)ida.count;
            ids = q4_alloc((n + greedy + generate + 1) * sizeof(int));
            for (int i = 0; i < n; i++) ids[i] = [ida[i] intValue];
        }
        if (print_ids) {
            printf("[");
            for (int i = 0; i < n; i++) printf(i ? ", %d" : "%d", ids[i]);
            printf("]\n");
            return 0;
        }

        double t0 = q4_now();
        Q4Model *m = q4_alloc(sizeof(Q4Model));
        q4_load(m, model);
        Q4Config *c = &m->c;
        const int full = !layers || layers >= c->n_layers;
        if (!full) c->n_layers = layers;
        Q4State *st = q4_alloc(sizeof(Q4State));
        if (gpu) {
            char sp[2048];
            if (!shaders) {  // next to the binary
                snprintf(sp, sizeof sp, "%s", argv[0]);
                char *slash = strrchr(sp, '/');
                snprintf(slash ? slash + 1 : sp, sizeof sp - (slash ? slash + 1 - sp : 0), "qwen4_kernels.metal");
                shaders = sp;
            }
            double tg0 = q4_now();
            q4_gpu = q4_alloc(sizeof(Q4GPU));
            q4g_init(q4_gpu, m, shaders, n + greedy + generate + 4, chunk < 2048 ? chunk : 2048);  // larger chunks run in 2048s
            q4_gpu->profile = gpu == 2;
            q4_gpu->mmap_reads = !pread_only;
            q4_gpu->gemm = !no_gemm;
            q4_gpu->attn_grouped = !attn_per_head;
            if (keep_warm) q4g_keep_warm(q4_gpu);
            fprintf(stderr, "Metal: %s, decode path ready in %.1fs\n", q4_gpu->dev.name.UTF8String, q4_now() - tg0);
            const char *ths[4] = {"nominal", "fair", "serious", "critical"};
            fprintf(stderr, "thermal state at start: %s\n", ths[[[NSProcessInfo processInfo] thermalState]]);
        } else {
            q4_state_init(m, st, n + greedy + generate + 4);
        }
        fprintf(stderr, "loaded %d tensors from %d shards in %.1fs; %d layers, engram %d heads, sizes %lld..%lld, mult %llu %llu %llu\n",
                m->st.nt, m->st.nfiles, q4_now() - t0, c->n_layers, m->ple.n_heads, m->ple.sizes[0],
                m->ple.sizes[m->ple.n_heads - 1], m->ple.mult[0], m->ple.mult[1], m->ple.mult[2]);

        if (engram_rows) {  // hash test: engram row indices only, chunk by chunk, then exit
            int64_t *rows = q4_alloc((size_t)n * m->ple.n_heads * sizeof(int64_t));
            for (int c0 = 0; c0 < n; c0 += chunk) {
                const int len = n - c0 < chunk ? n - c0 : chunk;
                q4_engram_rows(m, st, ids + c0, len, rows + (size_t)c0 * m->ple.n_heads);
                q4_engram_advance(st, ids + c0, len);
            }
            FILE *f = fopen(engram_rows, "wb");
            if (!f) q4_die("cannot write %s", engram_rows);
            fwrite(rows, sizeof(int64_t), (size_t)n * m->ple.n_heads, f);
            fclose(f);
            return 0;
        }

        if (force_router) {
            NSData *fr = [NSData dataWithContentsOfFile:@(force_router)];
            const size_t row = (size_t)c->n_layers * c->topk * sizeof(int);
            if (!fr || fr.length % row) q4_die("%s: not an int32 [n][%d][%d] routing file", force_router, c->n_layers, c->topk);
            q4_force_n = (int)(fr.length / row);
            int *buf = q4_alloc(fr.length);
            memcpy(buf, fr.bytes, fr.length);
            q4_force_router = buf;
            fprintf(stderr, "forcing routing from %s for %d positions\n", force_router, q4_force_n);
        }

        if (force_qsa) {
            const size_t row = (size_t)(c->idx_budget / c->idx_ratio) * sizeof(int);
            for (int l = 0; l < c->n_layers; l++) {
                if (!c->is_attn[l]) continue;
                NSString *f = [NSString stringWithFormat:@"%s/qsa_L%d.i32", force_qsa, l];
                NSData *d = [NSData dataWithContentsOfFile:f];
                if (!d || d.length % row) q4_die("%s: missing or not int32 [n][%zu]", f.UTF8String, row / 4);
                int *buf = q4_alloc(d.length);
                memcpy(buf, d.bytes, d.length);
                q4_force_qsa[l] = buf;
                q4_force_qsa_n = (int)(d.length / row);
            }
            fprintf(stderr, "forcing QSA selection from %s for %d positions\n", force_qsa, q4_force_qsa_n);
        }

        Q4Dump D = {0};
        Q4Dump *Dp = NULL;
        const int KB = c->idx_budget / c->idx_ratio, TOPK = 64;
        if (dump) {
            [[NSFileManager defaultManager] createDirectoryAtPath:@(dump) withIntermediateDirectories:YES attributes:nil error:nil];
            for (NSString *f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(dump) error:nil])
                if ([f hasSuffix:@".f32"] || [f hasSuffix:@".i32"] || [f hasSuffix:@".i64"])
                    [[NSFileManager defaultManager] removeItemAtPath:[@(dump) stringByAppendingPathComponent:f] error:nil];
            D.dir = dump;
            if (positions) {
                NSArray *pa = q4_json_list(positions, @"positions");
                D.npos = (int)pa.count;
                D.pos = q4_alloc(D.npos * sizeof(int));
                for (int i = 0; i < D.npos; i++) D.pos[i] = [pa[i] intValue];
            } else {
                D.npos = n;
                D.pos = q4_alloc(n * sizeof(int));
                for (int i = 0; i < n; i++) D.pos[i] = i;
            }
            D.S = n;
            D.router = q4_alloc((size_t)n * c->n_layers * c->topk * sizeof(int));
            if (c->ple_layer >= 0 && c->ple_layer < c->n_layers) D.engram = q4_alloc((size_t)n * m->ple.n_heads * sizeof(int64_t));
            for (int l = 0; l < c->n_layers; l++)
                if (c->is_attn[l]) D.qsa[l] = q4_alloc((size_t)n * KB * sizeof(int));
            Dp = &D;
        }
        if (router_out && !dump) {  // routing of every prompt position, nothing else
            D.S = n;
            D.router = q4_alloc((size_t)n * c->n_layers * c->topk * sizeof(int));
            Dp = &D;
        }
        int *top_ids = NULL;
        float *top_vals = NULL, *lse = NULL;
        if (full) {
            top_ids = q4_alloc((size_t)n * TOPK * sizeof(int));
            top_vals = q4_alloc((size_t)n * TOPK * sizeof(float));
            lse = q4_alloc((size_t)n * sizeof(float));
        }

        // Prefill, chunk by chunk.
        double tp = q4_now();
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int len = n - c0 < chunk ? n - c0 : chunk;
            double tc = q4_now();
            uint64_t b0 = q4_bytes_read;
            q4_run(m, st, ids + c0, len, Dp, TOPK, full ? top_ids + (size_t)c0 * TOPK : NULL,
                       full ? top_vals + (size_t)c0 * TOPK : NULL, full ? lse + c0 : NULL);
            fprintf(stderr, "  tokens %d..%d: %.1fs, expert reads %.2f GB\n", c0, c0 + len - 1, q4_now() - tc,
                    (q4_bytes_read - b0) / 1e9);
        }
        fprintf(stderr, "prefill %d tokens in %.3fs (%.2f tok/s)\n", n, q4_now() - tp, n / (q4_now() - tp));
        q4_gpu_stats("prefill", n);
        if (force_qsa)
            fprintf(stderr, "forced QSA selection: %d (query, layer) selections overridden; max score gap %.3g\n",
                    q4_qsa_flips, q4_qsa_max_gap);
        if (force_router)
            fprintf(stderr, "forced routing: %d (token, layer) choices overridden; max logit gap %.3g (rel %.3g)\n",
                    q4_forced_flips, q4_forced_max_gap, q4_forced_max_rel);

        if (router_out) {
            FILE *rf = fopen(router_out, "wb");
            if (!rf) q4_die("cannot write %s", router_out);
            fwrite(D.router, sizeof(int), (size_t)n * c->n_layers * c->topk, rf);
            fclose(rf);
        }
        if (dump) {
            q4_write_file(dump, "router_ids.i32", D.router, (size_t)n * c->n_layers * c->topk * sizeof(int));
            if (D.engram) q4_write_file(dump, "engram_rows.i64", D.engram, (size_t)n * m->ple.n_heads * sizeof(int64_t));
            for (int l = 0; l < c->n_layers; l++)
                if (D.qsa[l]) {
                    char nm[64];
                    snprintf(nm, sizeof nm, "qsa_L%d.i32", l);
                    q4_write_file(dump, nm, D.qsa[l], (size_t)n * KB * sizeof(int));
                }
            if (full) {
                q4_write_file(dump, "logits_top.i32", top_ids, (size_t)n * TOPK * sizeof(int));
                q4_write_file(dump, "logits_top.f32", top_vals, (size_t)n * TOPK * sizeof(float));
                q4_write_file(dump, "logits_lse.f32", lse, (size_t)n * sizeof(float));
            }
        }

        if (duration && full && q4_gpu) {
            // Sustained generation for `duration` seconds: sessions of up to --generate sampled tokens from
            // the prompt (the state is reset and the prompt prefilled again after each session), with decode
            // speed and the thermal state each minute.
            const char *th[4] = {"nominal", "fair", "serious", "critical"};
            const int im_end = 248046, eot = 248044, cap_gen = generate ? generate : 2000;
            uint64_t rng = seed * 0x9E3779B97F4A7C15ull + 1;
            int *gen = q4_alloc((cap_gen + 1) * sizeof(int));
            int ti[64], minute = 0, sessions = 0, tok_min = 0, total = 0;
            float tv[64], tl;
            double t_start = q4_now(), t_mark = t_start, dec_min = 0;
            fprintf(stderr, "duration test: %d s, sessions of up to %d tokens, temp %.2f, top-p %.2f\n", duration, cap_gen, temp, top_p);
            printf("minute\ttokens\tdecode_s\tdecode_tok_s\twall_tok_s\tthermal_state\n");
            fflush(stdout);
            q4_gpu_stats("prefill", n);  // reset the counters
            while (q4_now() - t_start < duration) {
                if (sessions++) {
                    q4g_reset(q4_gpu);
                    st->pos = 0;
                    q4_run(m, st, ids, n, NULL, TOPK, top_ids, top_vals, lse);
                }
                memcpy(ti, top_ids + (size_t)(n - 1) * TOPK, sizeof ti);
                memcpy(tv, top_vals + (size_t)(n - 1) * TOPK, sizeof tv);
                int ng = 0;
                for (int k = 0; k < cap_gen && q4_now() - t_start < duration; k++) {
                    const int next = q4_sample(ti, tv, TOPK, temp, top_p, &rng);
                    gen[ng++] = next;
                    if (next == im_end || next == eot || q4_loop_period(gen, ng)) break;
                    const double t0 = q4_now();
                    q4_run(m, st, &next, 1, NULL, TOPK, ti, tv, &tl);
                    dec_min += q4_now() - t0, tok_min++, total++;
                    if (q4_now() - t_mark >= 60) {
                        printf("%d\t%d\t%.1f\t%.2f\t%.2f\t%s\n", ++minute, tok_min, dec_min, tok_min / dec_min,
                               tok_min / (q4_now() - t_mark), th[[[NSProcessInfo processInfo] thermalState]]);
                        fflush(stdout);
                        fprintf(stderr, "minute %d:\n", minute);
                        q4_gpu_stats("decode", tok_min);  // where the time went this minute (resets the counters)
                        t_mark = q4_now(), dec_min = 0, tok_min = 0;
                    }
                }
            }
            fprintf(stderr, "duration test: %d tokens in %d sessions over %.0f s\n", total, sessions, q4_now() - t_start);
            q4_mem_report();
            return 0;
        }

        if (greedy && full) {
            // Step g's top-2 (ids and logits): the prompt's last position, then each generated token's.
            int ti[2] = {top_ids[(size_t)(n - 1) * TOPK], top_ids[(size_t)(n - 1) * TOPK + 1]};
            float tv[2] = {top_vals[(size_t)(n - 1) * TOPK], top_vals[(size_t)(n - 1) * TOPK + 1]}, tl;
            NSMutableArray *ga = [NSMutableArray array], *top2 = [NSMutableArray array];
            double tg = q4_now();
            for (int g = 0; g < greedy; g++) {
                int next = ti[0];
                [ga addObject:@(next)];
                [top2 addObject:@[ @(ti[0]), @(tv[0]), @(ti[1]), @(tv[1]) ]];
                if (g + 1 == greedy) break;
                q4_run(m, st, &next, 1, NULL, 2, ti, tv, &tl);
            }
            const double dt = q4_now() - tg;
            fprintf(stderr, "greedy %d tokens in %.1fs (%.2f tok/s)\n", greedy, dt, (greedy - 1) / dt);
            q4_gpu_stats("greedy", greedy - 1);
            NSData *out = [NSJSONSerialization dataWithJSONObject:@{@"generated" : ga, @"top2" : top2, @"seconds" : @(dt)}
                                                          options:0 error:nil];
            if (greedy_out) [out writeToFile:@(greedy_out) atomically:YES];
            else fwrite(out.bytes, 1, out.length, stdout), putchar('\n');
        }

        if (generate && full) {
            // Sampled (or greedy at --temp 0) generation from the top 64 logits, stopping at
            // <|im_end|> or <|endoftext|>, streaming text to stdout, with the loop detector.
            const int im_end = 248046, eot = 248044;
            int ti[64];
            float tv[64], tl;
            memcpy(ti, top_ids + (size_t)(n - 1) * TOPK, sizeof ti);
            memcpy(tv, top_vals + (size_t)(n - 1) * TOPK, sizeof tv);
            uint64_t rng = seed * 0x9E3779B97F4A7C15ull + 1;
            int *gen = q4_alloc((generate + 1) * sizeof(int)), ng = 0, period = 0;
            const char *stop = "length";
            char sbuf[4096];
            int sn = 0;
            double tg = q4_now();
            for (int g = 0; g < generate; g++) {
                int next = q4_sample(ti, tv, TOPK, temp, top_p, &rng);
                gen[ng++] = next;
                sn += q4_detok_bytes(&tok, next, sbuf + sn, (int)sizeof sbuf - sn);
                q4_stream_utf8(stdout, sbuf, &sn);
                if (next == im_end || next == eot) { stop = next == im_end ? "im_end" : "endoftext"; break; }
                if ((period = q4_loop_period(gen, ng)) && loop_stop) { stop = "loop"; break; }
                if (g + 1 < generate) q4_run(m, st, &next, 1, NULL, TOPK, ti, tv, &tl);
            }
            fwrite(sbuf, 1, sn, stdout);
            printf("\n");
            const double dt_ = q4_now() - tg;
            if (!period) period = q4_loop_period(gen, ng);
            fprintf(stderr, "generated %d tokens in %.1fs (%.2f tok/s), stop: %s%s\n", ng, dt_, ng / dt_, stop,
                    period ? [NSString stringWithFormat:@", loop with period %d", period].UTF8String : "");
            q4_gpu_stats("generate", ng - 1);
            if (gen_out) {
                NSMutableArray *ga = [NSMutableArray array], *pa = [NSMutableArray array];
                for (int i = 0; i < ng; i++) [ga addObject:@(gen[i])];
                for (int i = 0; i < n; i++) [pa addObject:@(ids[i])];
                NSData *out = [NSJSONSerialization dataWithJSONObject:@{@"prompt_ids" : pa, @"generated" : ga, @"stop" : @(stop),
                                                                        @"loop_period" : @(period), @"seconds" : @(dt_)}
                                                              options:0 error:nil];
                [out writeToFile:@(gen_out) atomically:YES];
            }
        }
    }
    q4_mem_report();
    return 0;
}
