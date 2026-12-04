// qwen4_tokenizer.h — exact Qwen (3.5 / 4) byte-level BPE encoding on top of qwen4_bpe.h.
//
// The pre-tokenizer implements the tokenizer.json split regex exactly, alternative by
// alternative, with Unicode classes:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// It also honours `ignore_merges` (a pre-token that is itself in the vocabulary is emitted
// as is) and splits added tokens first (leftmost, longest), as HF tokenizers does.
#pragma once
#include "qwen4_bpe.h"
#include "qwen4_unicode.h"

static int q4u_in(const uint32_t (*r)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid - 1;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
#define Q4U_N(t) ((int)(sizeof(t) / sizeof(t[0])))
static inline int q4u_isL(uint32_t c) { return c < 0x80 ? ((c | 32) - 'a' < 26u) : q4u_in(q4u_L, Q4U_N(q4u_L), c); }
static inline int q4u_isM(uint32_t c) { return c >= 0x300 && q4u_in(q4u_M, Q4U_N(q4u_M), c); }
static inline int q4u_Nn(uint32_t c) { return c < 0x80 ? (c - '0' < 10u) : q4u_in(q4u_N, Q4U_N(q4u_N), c); }
static inline int q4u_S(uint32_t c) { return q4u_in(q4u_WS, Q4U_N(q4u_WS), c); }
static inline int q4u_CRLF(uint32_t c) { return c == '\r' || c == '\n'; }
static inline int q4u_LM(uint32_t c) { return q4u_isL(c) || q4u_isM(c); }
static inline int q4u_other(uint32_t c) { return !q4u_S(c) && !q4u_isL(c) && !q4u_isM(c) && !q4u_Nn(c); }

// Decode UTF-8 into code points with their byte offsets; an invalid byte becomes U+FFFD.
static int q4u_decode(const uint8_t *s, int len, uint32_t *cp, int *off) {
    int n = 0, i = 0;
    while (i < len) {
        uint8_t c = s[i];
        int k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        uint32_t v = k == 1 ? c : k == 2 ? c & 31 : k == 3 ? c & 15 : c & 7;
        int ok = k > 0 && i + k <= len;
        for (int j = 1; ok && j < k; j++) {
            if ((s[i + j] & 0xC0) != 0x80) ok = 0;
            else v = (v << 6) | (s[i + j] & 63);
        }
        off[n] = i;
        cp[n++] = ok ? v : 0xFFFD;
        i += ok ? k : 1;
    }
    off[n] = len;
    return n;
}

static int q4u_ieq(uint32_t c, char lower) {
    if (lower == 's' && c == 0x17F) return 1;  // LATIN SMALL LETTER LONG S folds to s
    return c < 0x80 && (char)(c | 32) == lower;
}

// One regex match starting at code point i (n code points); returns the end index.
static int q4u_match(const uint32_t *c, int n, int i) {
    // 1. contractions
    if (c[i] == '\'' && i + 1 < n) {
        static const char *alts[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (int a = 0; a < 7; a++) {
            int k = (int)strlen(alts[a]), ok = i + 1 + k <= n;
            for (int j = 0; ok && j < k; j++) ok = q4u_ieq(c[i + 1 + j], alts[a][j]);
            if (ok) return i + 1 + k;
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (!q4u_CRLF(c[i]) && !q4u_isL(c[i]) && !q4u_Nn(c[i]) && i + 1 < n && q4u_LM(c[i + 1])) {
        int j = i + 1;
        while (j < n && q4u_LM(c[j])) j++;
        return j;
    }
    if (q4u_LM(c[i])) {
        int j = i;
        while (j < n && q4u_LM(c[j])) j++;
        return j;
    }
    // 3. \p{N}
    if (q4u_Nn(c[i])) return i + 1;
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        int j = i;
        if (c[j] == ' ' && j + 1 < n && q4u_other(c[j + 1])) j++;
        if (q4u_other(c[j])) {
            while (j < n && q4u_other(c[j])) j++;
            while (j < n && q4u_CRLF(c[j])) j++;
            return j;
        }
    }
    // 5. \s*[\r\n]+ : up to and including the last CR/LF of the whitespace run
    int e = i;
    while (e < n && q4u_S(c[e])) e++;
    if (e > i) {
        int last = -1;
        for (int j = i; j < e; j++)
            if (q4u_CRLF(c[j])) last = j;
        if (last >= 0) return last + 1;
        // 6. \s+(?!\S)
        if (e == n) return e;
        if (e - i > 1) return e - 1;
        // 7. \s+
        return e;
    }
    return i + 1;  // unreachable: every code point is in one of the classes above
}

// Encode text (len bytes) into out_ids; returns the number of ids. allow_special: recognise added
// tokens (template scaffolding); 0 for data, where control-token text stays ordinary text.
static int q4_tok_encode_ex(const q4_bpe *tok, const char *text, int len, int allow_special, uint32_t *out_ids, int max_ids) {
    uint32_t *cp = malloc((len + 1) * sizeof(uint32_t));
    int *off = malloc((len + 1) * sizeof(int));
    int out = 0, pos = 0;
    while (pos < len && out < max_ids) {
        // Added tokens: leftmost, then longest.
        int best_len = 0;
        uint32_t best_id = 0;
        for (int a = 0; allow_special && a < tok->n_added; a++) {
            int al = tok->added[a].len;
            if (al > best_len && pos + al <= len && !memcmp(text + pos, tok->added[a].str, al))
                best_len = al, best_id = tok->added[a].id;
        }
        if (best_len) {
            out_ids[out++] = best_id;
            pos += best_len;
            continue;
        }
        int end = len;
        for (int a = 0; allow_special && a < tok->n_added; a++) {
            const char *f = memmem(text + pos, end - pos, tok->added[a].str, tok->added[a].len);
            if (f && f - text < end) end = (int)(f - text);
        }
        int n = q4u_decode((const uint8_t *)text + pos, end - pos, cp, off);
        for (int i = 0; i < n && out < max_ids;) {
            int j = q4u_match(cp, n, i);
            const char *piece = text + pos + off[i];
            int plen = off[j] - off[i];
            const int64_t id = tok->ignore_merges ? q4_bpe_lookup(tok, (const uint8_t *)piece, plen) : -1;
            if (id >= 0) out_ids[out++] = (uint32_t)id;  // ignore_merges
            else out += q4_bpe_merge(tok, (const uint8_t *)piece, plen, out_ids + out, max_ids - out);
            i = j;
        }
        pos = end;
    }
    free(cp), free(off);
    return out;
}

static int q4_tok_encode(const q4_bpe *tok, const char *text, int len, uint32_t *out_ids, int max_ids) {
    return q4_tok_encode_ex(tok, text, len, 1, out_ids, max_ids);
}
