#ifndef QWEN4_TOKENIZER_H
#define QWEN4_TOKENIZER_H

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t bos_id;
    uint32_t eos_id;
    char   **tokens;
    uint16_t *tok_lens;

    // Open-addressing hash table: token bytes -> token id
    uint32_t tok_ht_mask;
    uint32_t *tok_ht_keys; // index + 1 (0 = empty)

    // Open-addressing hash table: merge "a b" -> rank (0..n_merges-1)
    uint32_t merge_ht_mask;
    char   **merges;
    uint16_t *merge_lens;
    uint32_t *merge_ht_keys; // rank + 1 (0 = empty)

    // GPT-2 byte <-> UTF-8 char tables
    char     byte_to_utf8[256][4];
    uint8_t  byte_to_utf8_len[256];
    int16_t  cp_to_byte[512];
} qwen4_tok_t;

static inline uint64_t fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void init_gpt2_byte_tables(qwen4_tok_t *t) {
    for (int i = 0; i < 512; i++) t->cp_to_byte[i] = -1;
    uint8_t is_direct[256] = {0};
    for (int b = 33; b <= 126; b++) is_direct[b] = 1;
    for (int b = 161; b <= 172; b++) is_direct[b] = 1;
    for (int b = 174; b <= 255; b++) is_direct[b] = 1;

    int extra = 256;
    for (int b = 0; b < 256; b++) {
        int cp = is_direct[b] ? b : extra++;
        t->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_to_utf8[b][0] = (char)cp;
            t->byte_to_utf8[b][1] = 0;
            t->byte_to_utf8_len[b] = 1;
        } else {
            t->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            t->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            t->byte_to_utf8[b][2] = 0;
            t->byte_to_utf8_len[b] = 2;
        }
    }
}

static int tok_lookup(const qwen4_tok_t *t, const char *s, size_t len) {
    uint32_t idx = (uint32_t)fnv1a_bytes(s, len) & t->tok_ht_mask;
    for (;;) {
        uint32_t entry = t->tok_ht_keys[idx];
        if (entry == 0) return -1;
        uint32_t id = entry - 1;
        if (t->tok_lens[id] == len && memcmp(t->tokens[id], s, len) == 0) return (int)id;
        idx = (idx + 1) & t->tok_ht_mask;
    }
}

static int merge_rank(const qwen4_tok_t *t, const char *a, size_t la, const char *b, size_t lb) {
    char buf[512];
    if (la + 1 + lb >= sizeof(buf)) return -1;
    memcpy(buf, a, la);
    buf[la] = ' ';
    memcpy(buf + la + 1, b, lb);
    size_t tot = la + 1 + lb;
    uint32_t idx = (uint32_t)fnv1a_bytes(buf, tot) & t->merge_ht_mask;
    for (;;) {
        uint32_t entry = t->merge_ht_keys[idx];
        if (entry == 0) return -1;
        uint32_t r = entry - 1;
        if (t->merge_lens[r] == tot && memcmp(t->merges[r], buf, tot) == 0) return (int)r;
        idx = (idx + 1) & t->merge_ht_mask;
    }
}

static int tok_load(qwen4_tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    init_gpt2_byte_tables(t);

    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen vocab"); return -1; }
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "Q4VB", 4) != 0) {
        fclose(f); return -1;
    }
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, f) != 4) { fclose(f); return -1; }
    t->n_vocab = hdr[0];
    t->n_merges = hdr[1];
    t->bos_id = hdr[2];
    t->eos_id = hdr[3];

    t->tokens = (char **)calloc(t->n_vocab, sizeof(char *));
    t->tok_lens = (uint16_t *)calloc(t->n_vocab, sizeof(uint16_t));

    uint32_t cap = 1;
    while (cap < t->n_vocab * 2) cap <<= 1;
    t->tok_ht_mask = cap - 1;
    t->tok_ht_keys = (uint32_t *)calloc(cap, sizeof(uint32_t));

    for (uint32_t i = 0; i < t->n_vocab; i++) {
        uint16_t l = 0;
        if (fread(&l, 2, 1, f) != 1) { fclose(f); return -1; }
        t->tok_lens[i] = l;
        t->tokens[i] = (char *)malloc(l + 1);
        if (l > 0 && fread(t->tokens[i], 1, l, f) != l) { fclose(f); return -1; }
        t->tokens[i][l] = 0;
        uint32_t idx = (uint32_t)fnv1a_bytes(t->tokens[i], l) & t->tok_ht_mask;
        while (t->tok_ht_keys[idx] != 0) idx = (idx + 1) & t->tok_ht_mask;
        t->tok_ht_keys[idx] = i + 1;
    }

    t->merges = (char **)calloc(t->n_merges, sizeof(char *));
    t->merge_lens = (uint16_t *)calloc(t->n_merges, sizeof(uint16_t));
    uint32_t mcap = 1;
    while (mcap < t->n_merges * 2) mcap <<= 1;
    t->merge_ht_mask = mcap - 1;
    t->merge_ht_keys = (uint32_t *)calloc(mcap, sizeof(uint32_t));

    for (uint32_t i = 0; i < t->n_merges; i++) {
        uint16_t l = 0;
        if (fread(&l, 2, 1, f) != 1) { fclose(f); return -1; }
        t->merge_lens[i] = l;
        t->merges[i] = (char *)malloc(l + 1);
        if (l > 0 && fread(t->merges[i], 1, l, f) != l) { fclose(f); return -1; }
        t->merges[i][l] = 0;
        uint32_t idx = (uint32_t)fnv1a_bytes(t->merges[i], l) & t->merge_ht_mask;
        while (t->merge_ht_keys[idx] != 0) idx = (idx + 1) & t->merge_ht_mask;
        t->merge_ht_keys[idx] = i + 1;
    }

    fclose(f);
    return 0;
}

// Decode a single token id to raw UTF-8 bytes in out (returns byte length)
static size_t tok_decode_piece(const qwen4_tok_t *t, uint32_t id, char *out, size_t max_out) {
    if (id >= t->n_vocab) return 0;
    const unsigned char *s = (const unsigned char *)t->tokens[id];
    size_t len = t->tok_lens[id];
    // Special tokens like <|im_end|> start with '<|' -> return empty or raw
    if (len >= 4 && s[0] == '<' && s[1] == '|') {
        size_t n = (len < max_out - 1) ? len : max_out - 1;
        memcpy(out, s, n);
        out[n] = 0;
        return n;
    }
    size_t o = 0;
    for (size_t i = 0; i < len && o + 1 < max_out; ) {
        int cp = 0;
        if (s[i] < 0x80) {
            cp = s[i++];
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((s[i] & 0x1F) << 6) | (s[i+1] & 0x3F);
            i += 2;
        } else {
            out[o++] = (char)s[i++];
            continue;
        }
        if (cp >= 0 && cp < 512 && t->cp_to_byte[cp] >= 0) {
            out[o++] = (char)t->cp_to_byte[cp];
        } else if (cp < 0x80) {
            out[o++] = (char)cp;
        }
    }
    out[o] = 0;
    return o;
}

// BPE-encode a single pre-tokenized chunk into ids[]
static int tok_encode_chunk(const qwen4_tok_t *t, const char *text, size_t len, int *ids, int max_ids) {
    if (len == 0) return 0;
    typedef struct { char *s; size_t l; int prev, next; } sym_t;
    sym_t *syms = (sym_t *)malloc(len * sizeof(sym_t));
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)text[i];
        uint8_t ul = t->byte_to_utf8_len[b];
        syms[i].s = (char *)malloc(ul + 1);
        memcpy(syms[i].s, t->byte_to_utf8[b], ul + 1);
        syms[i].l = ul;
        syms[i].prev = (int)i - 1;
        syms[i].next = (i + 1 < len) ? (int)(i + 1) : -1;
    }

    for (;;) {
        int best_rank = 0x7FFFFFFF;
        int best_i = -1;
        for (int i = 0; i >= 0; i = syms[i].next) {
            int j = syms[i].next;
            if (j < 0) break;
            int r = merge_rank(t, syms[i].s, syms[i].l, syms[j].s, syms[j].l);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        int j = syms[best_i].next;
        size_t nl = syms[best_i].l + syms[j].l;
        char *ns = (char *)malloc(nl + 1);
        memcpy(ns, syms[best_i].s, syms[best_i].l);
        memcpy(ns + syms[best_i].l, syms[j].s, syms[j].l);
        ns[nl] = 0;
        free(syms[best_i].s);
        free(syms[j].s);
        syms[best_i].s = ns;
        syms[best_i].l = nl;
        syms[best_i].next = syms[j].next;
        if (syms[j].next >= 0) syms[syms[j].next].prev = best_i;
    }

    int out_n = 0;
    for (int i = 0; i >= 0 && out_n < max_ids; i = syms[i].next) {
        int id = tok_lookup(t, syms[i].s, syms[i].l);
        if (id >= 0) ids[out_n++] = id;
        free(syms[i].s);
    }
    free(syms);
    return out_n;
}

static inline int is_ascii_alpha(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static inline int is_ascii_digit(unsigned char c) { return (c >= '0' && c <= '9'); }

// Pre-tokenize plain text (Qwen4 style: single digits, space+word, separate newlines/punctuation)
static int tok_encode_plain(const qwen4_tok_t *t, const char *text, size_t len, int *ids, int max_ids) {
    int out_n = 0;
    size_t i = 0;
    while (i < len && out_n < max_ids) {
        unsigned char c = (unsigned char)text[i];
        size_t start = i;
        if (c == '\n' || c == '\r') {
            while (i < len && (text[i] == '\n' || text[i] == '\r')) i++;
        } else if (is_ascii_digit(c)) {
            i++; // Qwen4 splits digits 1 by 1
        } else if (c == ' ' && i + 1 < len && is_ascii_alpha((unsigned char)text[i + 1])) {
            i++;
            while (i < len && is_ascii_alpha((unsigned char)text[i])) i++;
        } else if (is_ascii_alpha(c)) {
            while (i < len && is_ascii_alpha((unsigned char)text[i])) i++;
        } else if (c == ' ' && i + 1 < len && text[i + 1] != ' ' && text[i + 1] != '\n' && !is_ascii_digit((unsigned char)text[i + 1])) {
            i += 2;
        } else {
            i++;
        }
        out_n += tok_encode_chunk(t, text + start, i - start, ids + out_n, max_ids - out_n);
    }
    return out_n;
}

// Encode a Qwen4 chat turn: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
static int tok_encode_chat(const qwen4_tok_t *t, const char *user_msg, int *ids, int max_ids, int enable_think) {
    int n = 0;
    int im_start = tok_lookup(t, "<|im_start|>", 12);
    int im_end   = tok_lookup(t, "<|im_end|>", 10);
    int think_o  = tok_lookup(t, "<think>", 7);
    int think_c  = tok_lookup(t, "</think>", 8);
    if (im_start < 0) im_start = 248045;
    if (im_end   < 0) im_end   = 248046;

    if (n < max_ids) ids[n++] = im_start;
    n += tok_encode_plain(t, "user\n", 5, ids + n, max_ids - n);
    n += tok_encode_plain(t, user_msg, strlen(user_msg), ids + n, max_ids - n);
    if (n < max_ids) ids[n++] = im_end;
    n += tok_encode_plain(t, "\n", 1, ids + n, max_ids - n);
    if (n < max_ids) ids[n++] = im_start;
    n += tok_encode_plain(t, "assistant\n", 10, ids + n, max_ids - n);
    if (!enable_think && think_o >= 0 && think_c >= 0) {
        if (n < max_ids) ids[n++] = think_o;
        n += tok_encode_plain(t, "\n\n", 2, ids + n, max_ids - n);
        if (n < max_ids) ids[n++] = think_c;
        n += tok_encode_plain(t, "\n\n", 2, ids + n, max_ids - n);
    }
    return n;
}

// Multi-turn chat encoder: body format "\x1Euser\x1Fmsg\x1Eassistant\x1Fmsg..." (falls back to single turn)
static int tok_encode_chat_history(const qwen4_tok_t *t, const char *body, int *ids, int max_ids, int enable_think) {
    if (!body || body[0] != 0x1E) return tok_encode_chat(t, body ? body : "", ids, max_ids, enable_think);
    int n = 0;
    int im_start = tok_lookup(t, "<|im_start|>", 12);
    int im_end   = tok_lookup(t, "<|im_end|>", 10);
    int think_o  = tok_lookup(t, "<think>", 7);
    int think_c  = tok_lookup(t, "</think>", 8);
    if (im_start < 0) im_start = 248045;
    if (im_end   < 0) im_end   = 248046;

    // Concise plain-text system prompt (prevents emoji spam)
    const char *sys_p = "system\nYou are Qwen4, a helpful and concise assistant. Respond clearly without emojis.";
    if (n < max_ids) ids[n++] = im_start;
    n += tok_encode_plain(t, sys_p, strlen(sys_p), ids + n, max_ids - n);
    if (n < max_ids) ids[n++] = im_end;
    n += tok_encode_plain(t, "\n", 1, ids + n, max_ids - n);

    const char *p = body;
    while (*p == 0x1E && n < max_ids - 16) {
        p++;
        const char *sep = strchr(p, 0x1F);
        if (!sep) break;
        const char *next = strchr(sep + 1, 0x1E);
        size_t rlen = (size_t)(sep - p);
        size_t mlen = next ? (size_t)(next - (sep + 1)) : strlen(sep + 1);
        if (n < max_ids) ids[n++] = im_start;
        n += tok_encode_plain(t, p, rlen, ids + n, max_ids - n);
        n += tok_encode_plain(t, "\n", 1, ids + n, max_ids - n);
        n += tok_encode_plain(t, sep + 1, mlen, ids + n, max_ids - n);
        if (n < max_ids) ids[n++] = im_end;
        n += tok_encode_plain(t, "\n", 1, ids + n, max_ids - n);
        if (!next) break;
        p = next;
    }
    if (n < max_ids) ids[n++] = im_start;
    n += tok_encode_plain(t, "assistant\n", 10, ids + n, max_ids - n);
    if (!enable_think && think_o >= 0 && think_c >= 0) {
        if (n < max_ids) ids[n++] = think_o;
        n += tok_encode_plain(t, "\n\n", 2, ids + n, max_ids - n);
        if (n < max_ids) ids[n++] = think_c;
        n += tok_encode_plain(t, "\n\n", 2, ids + n, max_ids - n);
    }
    return n;
}

#endif
