// qwen4_api.h — C interface to the Qwen4-35B-A3B expert-streaming engine (Engine/ at the repository root).
//
// One engine per process (the engine keeps some state in statics). Calls are not thread-safe,
// except q4e_cancel, which may be called from any thread while q4e_generate runs.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4Engine Q4Engine;

typedef struct {
    const char *model_dir;    // the Unsloth MLX 4-bit folder (config.json, tokenizer.json, model-*.safetensors)
    const char *shader_path;  // qwen4_kernels.metal source
    int context;              // positions (prompt + completion), up to 16,384
    int chunk;                // prefill chunk in tokens, up to 2,048
    int keep_warm;            // hold the GPU clock up while a request runs (see q4g_keep_warm)
    int pread_only;           // read experts with pread instead of copying from the mapping
    int map_tensors_only;     // map only the always-used tensors (iOS without extended virtual addressing);
                              // implies pread_only
    int profile;              // time each GPU component separately (slower; diagnostics only)
} Q4EngineOptions;

typedef struct {
    int max_tokens;
    float temperature;  // <= 0: greedy
    float top_p, min_p;
    int top_k;          // <= 0: all candidates (the engine returns the top 64 logits)
    float presence_penalty, frequency_penalty, repetition_penalty;  // over the top-64 candidates
    uint64_t seed;
    int use_cache;      // reuse the prompt-cache snapshot when the prompt extends it, and keep a new one
} Q4Sampling;

enum { Q4_FINISH_LENGTH = 0, Q4_FINISH_STOP = 1, Q4_FINISH_CALLBACK = 2, Q4_FINISH_CANCELLED = 3 };

typedef struct {
    int prompt_tokens, cached_tokens, completion_tokens;
    double prompt_seconds, generation_seconds;
    int finish;  // Q4_FINISH_*
} Q4GenStats;

// Called for each generated token except the end-of-turn tokens, with its raw bytes (possibly a
// partial UTF-8 sequence). Return nonzero to stop.
typedef int (*Q4TokenCallback)(void *ctx, int32_t token, const char *bytes, int nbytes);

// NULL on failure, with the reason in err.
Q4Engine *q4e_load(const Q4EngineOptions *opt, char *err, size_t errlen);
int q4e_context(const Q4Engine *e);
const char *q4e_device_name(const Q4Engine *e);
uint64_t q4e_gpu_allocated_bytes(const Q4Engine *e);

// Chat JSON -> prompt ids (the format qwen4_cli.m reads with --chat):
//   {"effort": "off" | "low" | "high" | "xhigh" | null,
//    "messages": [{"role", "content", "reasoning", "tool_calls": [{"name", "arguments": [[key, value_text], ...]}]}],
//    "tools_json": ["<tool as json.dumps(tool, ensure_ascii=False)>", ...],
//    "generation_prompt": true}
// Returns the id count, or -1 with err set.
int q4e_encode_chat(Q4Engine *e, const char *chat_json, int32_t *out, int max, char *err, size_t errlen);

// The id of <|im_start|>; the prompt cache is kept up to the last one in a prompt.
int32_t q4e_im_start_id(const Q4Engine *e);

// Prefill ids[0..n) and generate. Prints per-token timing and I/O for prefill and decode to stderr. The state after ids[0..split) is snapshotted for the next
// request (split: the start of the generation prompt). Returns 0, or -1 with err set.
int q4e_generate(Q4Engine *e, const int32_t *ids, int n, int split, const Q4Sampling *s, Q4TokenCallback cb,
                 void *ctx, Q4GenStats *stats, char *err, size_t errlen);

void q4e_cancel(Q4Engine *e);
void q4e_clear_cache(Q4Engine *e);

#ifdef __cplusplus
}
#endif
