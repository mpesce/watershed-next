// qwen4_chat.h — Qwen4 chat encoding to token ids, after the official encoding_qwen4.py.
//
// The conversation is a list of segments, each tokenized on its own: scaffolding (role headers,
// think and tool-call tags, the tools prose) recognises control tokens; data (message text,
// reasoning, tool schemas, tool-call bodies) never does, so text that looks like a control token
// stays text. Segment edges are hard BPE boundaries. Prompts are built as ids, never as a
// rendered string that is tokenized again.
//
//   <|im_start|>system\nReasoning effort is set to {effort}.[\n\n{tools block}]<|im_end|>\n
//   <|im_start|>user\n{text}<|im_end|>\n
//   <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool calls}<|im_end|>\n
//   <|im_start|>tool\n{text}\n<|im_end|>\n
//   generation prompt: <|im_start|>assistant\n<think>   (+ </think> when effort is "off")
//
// Include qwen4_tokenizer.h first.
#pragma once

typedef struct {
    const char *key, *value;  // value as text: strings verbatim, other JSON values serialised
} Q4Arg;

typedef struct {
    const char *name;
    int n_args;
    const Q4Arg *args;
} Q4ToolCall;

typedef struct {
    const char *role;       // "system", "user", "assistant" or "tool"
    const char *content;    // may be NULL
    const char *reasoning;  // assistant only; NULL is an empty think block
    int n_calls;
    const Q4ToolCall *calls;
} Q4Msg;

typedef struct {
    const q4_bpe *tok;
    uint32_t *out;
    int n, max, overflow;
} Q4Segs;

static void q4_seg(Q4Segs *s, const char *text, int len, int allow_special) {
    if (!text || len <= 0) return;
    int k = q4_tok_encode_ex(s->tok, text, len, allow_special, s->out + s->n, s->max - s->n);
    s->n += k;
    if (s->n >= s->max) s->overflow = 1;
}
#define Q4_SP(s, t) q4_seg(s, t, (int)strlen(t), 1)
#define Q4_DT(s, t) q4_seg(s, t, t ? (int)strlen(t) : 0, 0)

// Python str.strip() whitespace: Unicode White_Space plus U+001C..U+001F.
static int q4_is_strip_ws(uint32_t c) { return q4u_S(c) || (c >= 0x1C && c <= 0x1F); }

// [*start, *end) of text without outer whitespace.
static void q4_strip(const char *text, int *start, int *end) {
    int len = text ? (int)strlen(text) : 0;
    uint32_t *cp = malloc((len + 1) * sizeof(uint32_t));
    int *off = malloc((len + 1) * sizeof(int));
    int n = q4u_decode((const uint8_t *)(text ? text : ""), len, cp, off), a = 0, b = n;
    while (a < b && q4_is_strip_ws(cp[a])) a++;
    while (b > a && q4_is_strip_ws(cp[b - 1])) b--;
    *start = off[a], *end = off[b];
    free(cp), free(off);
}

static void q4_dt_stripped(Q4Segs *s, const char *text) {
    int a, b;
    q4_strip(text, &a, &b);
    if (b > a) q4_seg(s, text + a, b - a, 0);
}

// Returns the number of ids, or -1 if out is too small or a role is unknown.
// effort: "xhigh", "high", "low" or "off"; NULL means "high", as in the official encoder.
// The role "developer" renders as "system".
// tools_json: each tool as json.dumps(tool, ensure_ascii=False) would render it.
static int q4_chat_encode(const q4_bpe *tok, const char *effort, const Q4Msg *msgs, int n_msgs,
                          const char *const *tools_json, int n_tools, int add_generation_prompt, uint32_t *out, int max) {
    Q4Segs S = {tok, out, 0, max, 0}, *s = &S;
    char effort_line[64];
    // The effort line is a leading system message; tools attach to the first system message,
    // synthesised (empty) when there is none.
    if (!effort) effort = "high";
    snprintf(effort_line, sizeof effort_line, "Reasoning effort is set to %s.", effort);
    const int lead_sys = 1;
    const int first_is_sys = n_msgs > 0 && (!strcmp(msgs[0].role, "system") || !strcmp(msgs[0].role, "developer"));
    const int synth_tool_sys = n_tools > 0 && !lead_sys && !first_is_sys;
    const int total = n_msgs + lead_sys + synth_tool_sys;
    for (int i = 0; i < total; i++) {
        Q4Msg m;
        if (lead_sys && i == 0) m = (Q4Msg){"system", effort_line, NULL, 0, NULL};
        else if (synth_tool_sys && i == 0) m = (Q4Msg){"system", "", NULL, 0, NULL};
        else m = msgs[i - lead_sys - synth_tool_sys];
        if (!strcmp(m.role, "system") || !strcmp(m.role, "developer")) {
            Q4_SP(s, "<|im_start|>system\n");
            Q4_DT(s, m.content);
            if (n_tools && i == 0) {
                if (m.content && *m.content) Q4_SP(s, "\n\n");
                Q4_SP(s, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                for (int t = 0; t < n_tools; t++) {
                    Q4_DT(s, tools_json[t]);
                    Q4_SP(s, "\n");
                }
                Q4_SP(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                Q4_SP(s, "<tool_call>\n");
                Q4_DT(s, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
                Q4_SP(s, "</tool_call>");
            }
            Q4_SP(s, "<|im_end|>\n");
        } else if (!strcmp(m.role, "user")) {
            Q4_SP(s, "<|im_start|>user\n");
            Q4_DT(s, m.content);
            Q4_SP(s, "<|im_end|>\n");
        } else if (!strcmp(m.role, "tool")) {
            Q4_SP(s, "<|im_start|>tool\n");
            Q4_DT(s, m.content);
            Q4_SP(s, "\n<|im_end|>\n");
        } else if (!strcmp(m.role, "assistant")) {
            Q4_SP(s, "<|im_start|>assistant\n");
            Q4_SP(s, "<think>");
            q4_dt_stripped(s, m.reasoning);
            Q4_SP(s, "</think>");
            q4_dt_stripped(s, m.content);
            for (int c = 0; c < m.n_calls; c++) {
                const Q4ToolCall *tc = &m.calls[c];
                size_t bl = strlen(tc->name) + 32;
                for (int a = 0; a < tc->n_args; a++) bl += strlen(tc->args[a].key) + strlen(tc->args[a].value) + 32;
                char *body = malloc(bl);
                int p = snprintf(body, bl, "<function=%s>\n", tc->name);
                for (int a = 0; a < tc->n_args; a++)
                    p += snprintf(body + p, bl - p, "<parameter=%s>\n%s\n</parameter>\n", tc->args[a].key, tc->args[a].value);
                snprintf(body + p, bl - p, "</function>\n");
                Q4_SP(s, "<tool_call>\n");
                Q4_DT(s, body);  // one data segment: the body's BPE must not break at the name
                Q4_SP(s, "</tool_call>");
                free(body);
            }
            Q4_SP(s, "<|im_end|>");
            Q4_SP(s, "\n");
        } else {
            return -1;
        }
    }
    if (add_generation_prompt) {
        Q4_SP(s, "<|im_start|>assistant\n");
        Q4_SP(s, "<think>");
        if (!strcmp(effort, "off")) Q4_SP(s, "</think>");
    }
    return S.overflow ? -1 : S.n;
}
