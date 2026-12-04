// qwen4_bpe.h — byte-level BPE vocabulary and merges, loaded straight from a Hugging Face
// tokenizer.json (model type "BPE", ByteLevel pre-tokenizer and decoder, as Qwen 3.5 / 4 use).
//
// The vocabulary is held as raw bytes per id: byte-level BPE writes every byte as one printable
// code point (the GPT-2 byte-to-unicode table), and this file undoes that once at load, so encoding
// and decoding work on bytes throughout. Merges are a hash from (left id, right id) to
// (rank, merged id). Splitting text into pre-tokens is the caller's job (qwen4_tokenizer.h).
//
// Objective-C: the JSON is parsed with NSJSONSerialization.
#pragma once
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *str;
    int len;
    uint32_t id;
} q4_bpe_added;

typedef struct {
    uint32_t n_ids;          // largest id + 1
    const uint8_t **bytes;   // raw bytes of each id; NULL for unused ids
    uint16_t *nbytes;
    uint32_t byte_id[256];   // the id of each single byte
    int ignore_merges;       // a pre-token that is itself in the vocabulary is emitted as is
    q4_bpe_added *added;     // added tokens (special and not), matched as text before pre-tokenizing
    int n_added;
    uint64_t *mkey;          // merges: open addressing on (left << 32 | right); UINT64_MAX = empty
    uint32_t *mrank, *mout;
    uint32_t mmask;
    uint32_t *vslot;         // vocabulary by bytes: id + 1, 0 = empty
    uint32_t vmask;
} q4_bpe;

// The GPT-2 byte-to-unicode table: printable bytes keep their code point, the other 68 bytes are
// numbered from U+0100 in byte order. Returns the byte for a code point, or -1.
static int q4_bpe_cp_byte(uint32_t cp) {
    static int16_t inv[324];
    static int ready;
    if (!ready) {
        for (int i = 0; i < 324; i++) inv[i] = -1;
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            const int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            inv[printable ? b : 256 + extra++] = (int16_t)b;
        }
        ready = 1;
    }
    return cp < 324 ? inv[cp] : -1;
}

static uint32_t q4_bpe_fnv(const uint8_t *s, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) h = (h ^ s[i]) * 16777619u;
    return h;
}

static uint32_t q4_bpe_pair_hash(uint64_t key) { return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 32); }

// Rank of merging (a, b), or UINT32_MAX; the merged id in *out.
static uint32_t q4_bpe_pair(const q4_bpe *t, uint32_t a, uint32_t b, uint32_t *out) {
    const uint64_t key = (uint64_t)a << 32 | b;
    for (uint32_t h = q4_bpe_pair_hash(key) & t->mmask;; h = (h + 1) & t->mmask) {
        if (t->mkey[h] == UINT64_MAX) return UINT32_MAX;
        if (t->mkey[h] == key) {
            *out = t->mout[h];
            return t->mrank[h];
        }
    }
}

// The id whose bytes are exactly s[0..n), or -1.
static int64_t q4_bpe_lookup(const q4_bpe *t, const uint8_t *s, int n) {
    for (uint32_t h = q4_bpe_fnv(s, n) & t->vmask;; h = (h + 1) & t->vmask) {
        const uint32_t v = t->vslot[h];
        if (!v) return -1;
        if (t->nbytes[v - 1] == n && !memcmp(t->bytes[v - 1], s, n)) return v - 1;
    }
}

// Byte-level string (UTF-8 of byte-level code points) -> raw bytes. Returns the length, or -1.
static int q4_bpe_unbyte(const char *u, uint8_t *out, int cap) {
    const uint8_t *s = (const uint8_t *)u;
    int k = 0;
    while (*s) {
        uint32_t cp;
        if (s[0] < 0x80) cp = *s++;
        else if ((s[0] & 0xE0) == 0xC0 && s[1]) cp = (uint32_t)(s[0] & 0x1F) << 6 | (s[1] & 0x3F), s += 2;
        else return -1;  // every byte-level code point is below U+0800
        const int b = q4_bpe_cp_byte(cp);
        if (b < 0 || k == cap) return -1;
        out[k++] = (uint8_t)b;
    }
    return k;
}

static int q4_bpe_fail(char *err, size_t errlen, NSString *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg.UTF8String);
    return -1;
}

// Load tokenizer.json. Returns 0, or -1 with the reason in err. The tables live for the process.
static int q4_bpe_load(q4_bpe *t, const char *path, char *err, size_t errlen) {
    memset(t, 0, sizeof *t);
    @autoreleasepool {
        NSData *data = [NSData dataWithContentsOfFile:@(path) options:NSDataReadingMappedIfSafe error:nil];
        if (!data) return q4_bpe_fail(err, errlen, [NSString stringWithFormat:@"cannot read %s", path]);
        NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSDictionary *model = [root isKindOfClass:NSDictionary.class] ? root[@"model"] : nil;
        NSDictionary *vocab = model[@"vocab"];
        NSArray *merges = model[@"merges"];
        if (![model[@"type"] isEqual:@"BPE"] || ![vocab isKindOfClass:NSDictionary.class] || ![merges isKindOfClass:NSArray.class])
            return q4_bpe_fail(err, errlen, [NSString stringWithFormat:@"%s: not a BPE tokenizer.json", path]);
        t->ignore_merges = [model[@"ignore_merges"] boolValue];
        NSArray *added = [root[@"added_tokens"] isKindOfClass:NSArray.class] ? root[@"added_tokens"] : @[];

        uint32_t n = 0;
        for (NSString *k in vocab) n = MAX(n, [vocab[k] unsignedIntValue] + 1);
        for (NSDictionary *a in added) n = MAX(n, [a[@"id"] unsignedIntValue] + 1);
        t->n_ids = n;
        t->bytes = calloc(n, sizeof(uint8_t *));
        t->nbytes = calloc(n, sizeof(uint16_t));
        t->vmask = 1;
        while (t->vmask < 2 * vocab.count) t->vmask <<= 1;
        t->vslot = calloc(t->vmask, sizeof(uint32_t));
        t->vmask--;
        uint8_t buf[1024];
        for (NSString *k in vocab) {
            const uint32_t id = [vocab[k] unsignedIntValue];
            const int len = q4_bpe_unbyte(k.UTF8String, buf, (int)sizeof buf);
            if (len <= 0) return q4_bpe_fail(err, errlen, [NSString stringWithFormat:@"vocabulary entry %u is not byte-level", id]);
            uint8_t *copy = malloc(len);
            memcpy(copy, buf, len);
            t->bytes[id] = copy, t->nbytes[id] = (uint16_t)len;
            uint32_t h = q4_bpe_fnv(copy, len) & t->vmask;
            while (t->vslot[h]) h = (h + 1) & t->vmask;
            t->vslot[h] = id + 1;
        }
        for (int b = 0; b < 256; b++) {
            const uint8_t one = (uint8_t)b;
            const int64_t id = q4_bpe_lookup(t, &one, 1);
            if (id < 0) return q4_bpe_fail(err, errlen, [NSString stringWithFormat:@"no token for byte 0x%02x", b]);
            t->byte_id[b] = (uint32_t)id;
        }

        uint32_t cap = 1;
        while (cap < 2 * merges.count) cap <<= 1;
        t->mmask = cap - 1;
        t->mkey = malloc(cap * sizeof(uint64_t));
        t->mrank = malloc(cap * sizeof(uint32_t));
        t->mout = malloc(cap * sizeof(uint32_t));
        memset(t->mkey, 0xFF, cap * sizeof(uint64_t));
        uint32_t rank = 0;
        for (id m in merges) {
            NSString *l, *r;
            if ([m isKindOfClass:NSArray.class] && [m count] == 2) l = m[0], r = m[1];
            else if ([m isKindOfClass:NSString.class]) {  // older format: "left right"
                const NSRange sp = [m rangeOfString:@" "];
                if (sp.location == NSNotFound) return q4_bpe_fail(err, errlen, @"malformed merge");
                l = [m substringToIndex:sp.location], r = [m substringFromIndex:sp.location + 1];
            } else return q4_bpe_fail(err, errlen, @"malformed merge");
            NSNumber *li = vocab[l], *ri = vocab[r], *oi = vocab[[l stringByAppendingString:r]];
            if (!li || !ri || !oi) return q4_bpe_fail(err, errlen, [NSString stringWithFormat:@"merge %u refers to unknown tokens", rank]);
            const uint64_t key = (uint64_t)li.unsignedIntValue << 32 | ri.unsignedIntValue;
            uint32_t h = q4_bpe_pair_hash(key) & t->mmask;
            while (t->mkey[h] != UINT64_MAX && t->mkey[h] != key) h = (h + 1) & t->mmask;
            if (t->mkey[h] == UINT64_MAX)  // a repeated pair keeps its first (lowest) rank
                t->mkey[h] = key, t->mrank[h] = rank, t->mout[h] = oi.unsignedIntValue;
            rank++;
        }

        t->added = calloc(added.count ? added.count : 1, sizeof(q4_bpe_added));
        for (NSDictionary *a in added) {
            const char *s = [a[@"content"] UTF8String];
            const uint32_t id = [a[@"id"] unsignedIntValue];
            if (!s || !*s) continue;
            const int len = (int)strlen(s);
            uint8_t *copy = malloc(len);
            memcpy(copy, s, len);
            t->added[t->n_added++] = (q4_bpe_added){copy, len, id};
            t->bytes[id] = copy, t->nbytes[id] = (uint16_t)len;  // decoded as their text
        }
    }
    return 0;
}

// BPE-encode one pre-token s[0..n): start from single bytes and apply the lowest-ranked merge
// among adjacent pairs (leftmost on ties) until none applies. Writes at most max ids; returns
// the count written.
static int q4_bpe_merge(const q4_bpe *t, const uint8_t *s, int n, uint32_t *out, int max) {
    if (n <= 0) return 0;
    uint32_t sbuf[2][128];
    uint32_t *sym = n <= 128 ? sbuf[0] : malloc(n * sizeof(uint32_t));
    uint32_t *rank = n <= 128 ? sbuf[1] : malloc(n * sizeof(uint32_t));  // rank of (sym[i], sym[i + 1])
    uint32_t tmp;
    for (int i = 0; i < n; i++) sym[i] = t->byte_id[s[i]];
    for (int i = 0; i + 1 < n; i++) rank[i] = q4_bpe_pair(t, sym[i], sym[i + 1], &tmp);
    while (n > 1) {
        int best = -1;
        uint32_t br = UINT32_MAX;
        for (int i = 0; i + 1 < n; i++)
            if (rank[i] < br) br = rank[i], best = i;
        if (best < 0) break;
        q4_bpe_pair(t, sym[best], sym[best + 1], &sym[best]);
        memmove(sym + best + 1, sym + best + 2, (n - best - 2) * sizeof(uint32_t));
        memmove(rank + best + 1, rank + best + 2, (n > best + 2 ? n - best - 3 : 0) * sizeof(uint32_t));
        n--;
        if (best > 0) rank[best - 1] = q4_bpe_pair(t, sym[best - 1], sym[best], &tmp);
        if (best + 1 < n) rank[best] = q4_bpe_pair(t, sym[best], sym[best + 1], &tmp);
    }
    const int k = n < max ? n : max;
    memcpy(out, sym, k * sizeof(uint32_t));
    if (sym != sbuf[0]) free(sym), free(rank);
    return k;
}

// The bytes of token id into out (capacity cap); returns the count (0 for unused ids).
static int q4_detok_bytes(const q4_bpe *t, uint32_t id, char *out, int cap) {
    if (id >= t->n_ids || !t->bytes[id]) return 0;
    const int n = t->nbytes[id] < cap ? t->nbytes[id] : cap;
    memcpy(out, t->bytes[id], n);
    return n;
}
