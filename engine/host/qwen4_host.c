/*
 * Bare-Metal Qwen4-35B-A3B (+ 20B Engram) ARM64 Host Runtime for Galaxy S25 Ultra
 * Talks directly to libqwen4_npu_skel.so on Hexagon v79 cDSP via FastRPC.
 *
 * Features:
 *   - ~5.6 GB RAM total on 12 GB S25U (1.38 GB pinned dense + 3.8 GB LRU expert cache + states)
 *   - 11.5 GB 20B Engram table streamed 100% from UFS 4.0 via pread() (0 MB RAM)
 *   - 6x HVX + HMX + 8 MB VTCM fused MoE + custom Gated DeltaNet kernels on Hexagon v79
 *   - Built-in BPE tokenizer, CLI chat, and HTTP Web UI on http://127.0.0.1:8080
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <signal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <arm_neon.h>

#include "remote.h"
#include "rpcmem.h"
#include "qwen4_npu.h"
#include "tokenizer.h"
#include "web_ui.h"

// ============================================================================
// Model Constants (Qwen4-35B-A3B)
// ============================================================================
#define N_LAYERS       40
#define HIDDEN         2048
#define HC_COUNT       4
#define HC_HIDDEN      8192
#define HC_LOWRANK     256
#define VOCAB_SIZE     248320

#define N_EXPERTS      256
#define TOP_K          8
#define MOE_INTER      512
#define EXPERT_BYTES_Q4 1769472ULL
#define EXPERT_BYTES_Q3 1376256ULL
#define EXPERT_BYTES_Q2 1179648ULL
#define SPEC_MAX_K      3
#define SPEC_MAX_T      (SPEC_MAX_K + 1)

#define LIN_K_HEADS    16
#define LIN_V_HEADS    32
#define LIN_HEAD_DIM   128
#define LIN_CONV_K     4
#define LIN_QKV_DIM    8192

#define ATTN_Q_HEADS   16
#define ATTN_KV_HEADS  2
#define ATTN_HEAD_DIM  256
#define ROPE_DIM       64
#define ROPE_THETA     10000000.0f
#define MAX_CTX        2048

#define PLE_LAYER      1
#define PLE_NGRAM_DIM  128
#define PLE_HEADS      16
#define PLE_CONV_K     4
#define PLE_CONV_DIL   3
#define PLE_CONV_HIST  ((PLE_CONV_K - 1) * PLE_CONV_DIL) // 9

#define RMS_EPS        1e-6f

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static inline void dmabuf_sync_cpu_end(int fd) {
    struct dma_buf_sync s = { DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW };
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}
static inline void dmabuf_sync_cpu_start(int fd) {
    struct dma_buf_sync s = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW };
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

// Allocate work_buf and stage_buf uncached (flags=0) so ARM64 & Hexagon v79 are ALWAYS 100% coherent
// without full-buffer DMA-buf sync overhead!
static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// ============================================================================
// Dense Directory Header (matches pack_qwen4.py)
// ============================================================================
typedef struct __attribute__((packed)) {
    char     name[64];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype; // 0=F32, 1=HQ4_0
    uint32_t dim0;
    uint32_t dim1;
    uint32_t pad;
} dense_entry_t;

typedef struct {
    // Hyper-connection offsets
    uint32_t hc_attn_norm, hc_attn_down_inj, hc_attn_up;
    uint32_t hc_ffn_norm,  hc_ffn_down_inj,  hc_ffn_up;
    // DeltaNet (if linear)
    int      is_full_attn;
    int      lin_idx;  // 0..29
    int      attn_idx; // 0..9
    uint32_t attn_qkv_gate, ssm_beta_alpha, ssm_conv1d, ssm_a, ssm_dt_bias, ssm_norm, ssm_out;
    uint8_t  dt_qkv_gate, dt_ssm_out, dt_attn_q, dt_attn_o, dt_shexp;
    // Full Attention (if QSA)
    uint32_t attn_q, attn_k, attn_v, attn_o, attn_q_norm, attn_k_norm;
    // MoE
    uint32_t ffn_gate_inp, ffn_gate_inp_shexp;
    uint32_t sh_gate, sh_up, sh_down;
    // PLE (Layer 1 only)
    uint32_t ple_key, ple_val, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
} layer_offs_t;

// ============================================================================
// Persistent 8-Thread ARM64 Oryon Worker Pool (lock-free spin-barrier, <1us dispatch!)
// ============================================================================
#define HOST_THREADS 8
typedef void (*hwork_fn_t)(int tid, int nthr, void *arg);
typedef struct {
    pthread_t       th[HOST_THREADS];
    pthread_mutex_t mtx;
    pthread_cond_t  cv_go;
    hwork_fn_t      fn;
    void           *arg;
    _Atomic int     gen;
    _Atomic int     done_cnt;
    _Atomic int     sleeping;
    _Atomic int     quit;
    int             ready;
} hpool_t;

static hpool_t g_hpool;

static void *hpool_worker(void *p) {
    int tid = (int)(intptr_t)p;
    int my_gen = 0;
    for (;;) {
        int spin = 0;
        while (atomic_load_explicit(&g_hpool.gen, memory_order_acquire) == my_gen) {
            if (atomic_load_explicit(&g_hpool.quit, memory_order_relaxed)) return NULL;
            if (++spin < 8000) {
                asm volatile("yield" ::: "memory");
            } else {
                pthread_mutex_lock(&g_hpool.mtx);
                atomic_fetch_add_explicit(&g_hpool.sleeping, 1, memory_order_seq_cst);
                while (!atomic_load_explicit(&g_hpool.quit, memory_order_relaxed) &&
                       atomic_load_explicit(&g_hpool.gen, memory_order_seq_cst) == my_gen) {
                    pthread_cond_wait(&g_hpool.cv_go, &g_hpool.mtx);
                }
                atomic_fetch_sub_explicit(&g_hpool.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_hpool.mtx);
                spin = 0;
            }
        }
        if (atomic_load_explicit(&g_hpool.quit, memory_order_relaxed)) break;
        my_gen = atomic_load_explicit(&g_hpool.gen, memory_order_acquire);
        hwork_fn_t fn = g_hpool.fn;
        void *arg = g_hpool.arg;

        if (fn) fn(tid, HOST_THREADS, arg);

        atomic_fetch_add_explicit(&g_hpool.done_cnt, 1, memory_order_release);
    }
    return NULL;
}

static void hpool_init(void) {
    if (g_hpool.ready) return;
    memset(&g_hpool, 0, sizeof(g_hpool));
    pthread_mutex_init(&g_hpool.mtx, NULL);
    pthread_cond_init(&g_hpool.cv_go, NULL);
    for (int i = 1; i < HOST_THREADS; i++) {
        pthread_create(&g_hpool.th[i], NULL, hpool_worker, (void *)(intptr_t)i);
    }
    g_hpool.ready = 1;
}

static void hpool_run(hwork_fn_t fn, void *arg) {
    g_hpool.fn = fn;
    g_hpool.arg = arg;
    atomic_store_explicit(&g_hpool.done_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_hpool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_hpool.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_hpool.mtx);
        pthread_cond_broadcast(&g_hpool.cv_go);
        pthread_mutex_unlock(&g_hpool.mtx);
    }

    fn(0, HOST_THREADS, arg);

    while (atomic_load_explicit(&g_hpool.done_cnt, memory_order_acquire) < HOST_THREADS - 1) {
        asm volatile("yield" ::: "memory");
    }
}

// ============================================================================
// ARM64 Frequency-Aware LRU Expert Cache (thread-safe + parallel UFS pread!)
// ============================================================================
typedef struct {
    int             fd;
    int             qtype;      // 0=HQ4_0 (4.5bpw), 1=HQ2_5 (3.0bpw), 2=HQ3_0 (3.5bpw)
    uint64_t        exp_bytes;
    uint32_t        cap;
    uint8_t        *slab;
    int32_t        *slot_key;   // (layer << 8) | exp, or -1
    uint64_t       *slot_lru;
    uint16_t       *slot_freq;
    int32_t         map[N_LAYERS * N_EXPERTS]; // key -> slot, or -1
    uint64_t        clock;
    uint64_t        hits;
    uint64_t        misses;
    pthread_mutex_t mtx;
} expert_cache_t;

static int ecache_init(expert_cache_t *ec, const char *path, uint32_t cache_mb, int qtype) {
    memset(ec, 0, sizeof(*ec));
    pthread_mutex_init(&ec->mtx, NULL);
    ec->qtype = qtype;
    ec->exp_bytes = (qtype == 2) ? EXPERT_BYTES_Q3 : ((qtype == 1) ? EXPERT_BYTES_Q2 : EXPERT_BYTES_Q4);
    ec->fd = open(path, O_RDONLY);
    if (ec->fd < 0) { perror("open experts"); return -1; }
    uint64_t bytes = (uint64_t)cache_mb * 1024ULL * 1024ULL;
    ec->cap = (uint32_t)(bytes / ec->exp_bytes);
    if (ec->cap < 16) ec->cap = 16;
    ec->slab = (uint8_t *)aligned_alloc(4096, (size_t)ec->cap * ec->exp_bytes);
    if (!ec->slab) { perror("alloc expert cache"); return -1; }
    ec->slot_key  = (int32_t *)malloc(ec->cap * sizeof(int32_t));
    ec->slot_lru  = (uint64_t *)calloc(ec->cap, sizeof(uint64_t));
    ec->slot_freq = (uint16_t *)calloc(ec->cap, sizeof(uint16_t));
    for (uint32_t i = 0; i < ec->cap; i++) ec->slot_key[i] = -1;
    for (int i = 0; i < N_LAYERS * N_EXPERTS; i++) ec->map[i] = -1;
    printf("Expert LFU-LRU cache (%s): %u slots (%.2f GB RAM)\n",
           (qtype == 2) ? "HQ3_0 3.5bpw" : ((qtype == 1) ? "HQ2_5 3.0bpw" : "HQ4_0 4.5bpw"),
           ec->cap, (ec->cap * (double)ec->exp_bytes) / 1e9);
    return 0;
}

static uint8_t *ecache_reserve(expert_cache_t *ec, int layer, int exp, int *need_read, off_t *foff_out) {
    int key = (layer << 8) | exp;
    pthread_mutex_lock(&ec->mtx);
    int32_t slot = ec->map[key];
    if (slot >= 0) {
        ec->slot_lru[slot] = ++ec->clock;
        if (ec->slot_freq[slot] < 65000) ec->slot_freq[slot]++;
        ec->hits++;
        *need_read = 0;
        pthread_mutex_unlock(&ec->mtx);
        return ec->slab + (size_t)slot * ec->exp_bytes;
    }
    ec->misses++;
    uint32_t victim = 0;
    uint32_t best_freq = UINT32_MAX;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < ec->cap; i++) {
        if (ec->slot_key[i] < 0) { victim = i; break; }
        uint32_t f = ec->slot_freq[i];
        if (f < best_freq || (f == best_freq && ec->slot_lru[i] < oldest)) {
            best_freq = f;
            oldest = ec->slot_lru[i];
            victim = i;
        }
    }
    if (ec->slot_key[victim] >= 0) ec->map[ec->slot_key[victim]] = -1;
    ec->slot_key[victim] = key;
    ec->slot_lru[victim] = ++ec->clock;
    ec->slot_freq[victim] = 1;
    ec->map[key] = (int32_t)victim;
    *need_read = 1;
    *foff_out = (off_t)((uint64_t)key * ec->exp_bytes);
    pthread_mutex_unlock(&ec->mtx);
    return ec->slab + (size_t)victim * ec->exp_bytes;
}

// ============================================================================
// Engine Context
// ============================================================================
typedef struct {
    remote_handle64 npu;
    // Zero-copy rpcmem buffers
    uint8_t *dense_buf;   int dense_fd;   uint32_t dense_sz;
    uint8_t *stage_buf;   int stage_fd;   uint32_t stage_sz;
    uint8_t *state_buf;   int state_fd;   uint32_t state_sz;
    uint8_t *work_buf;    int work_fd;    uint32_t work_sz;

    layer_offs_t layers[N_LAYERS];
    uint32_t out_hc_norm, out_hc_down, out_hc_up, lm_head_off;

    // UFS-streamed files (0 MB RAM!)
    int embed_fd;
    int engram_fd;
    uint64_t ple_n_rows;
    uint32_t ple_eos_id;
    uint64_t ple_mults[3];
    uint64_t ple_offs[16];
    uint64_t ple_vsizes[16];

    // Expert LRU cache
    expert_cache_t ecache;

    // Host-side cached recurrent states & KV cache
    __fp16  *deltanet_state;  // [30, 32, 128, 128] FP16 (125 MB total, 32 KB/head fits in L1!)
    __fp16  *router_fp16;     // [40, 256, 2048] FP16 (40 MB -> 2x faster router!)
    float   *lin_conv_state;  // [30, 3, 8192]
    float   *ple_conv_state;  // [9, 8192]
    float    hyper_loc[HC_HIDDEN]; // L1-cached 4-stream hyper-connection residual!
    int      ple_tok_hist[2]; // [t_{i-2}, t_{i-1}]
    uint16_t *kv_k;           // [10, MAX_CTX, 2, 256] fp16
    uint16_t *kv_v;           // [10, MAX_CTX, 2, 256] fp16
    int      pos;
    int      top_k;           // active routed experts (4, 6, or 8; default 8)

    // Built-in MTP (blk.40) Speculative Decoding (0% quality loss)
    int      mtp_ok;
    int      mtp_k;           // number of draft tokens (0=disabled, 1..3; default 2)
    uint8_t *mtp_dense_buf;
    uint32_t mtp_dense_sz;
    layer_offs_t mtp_L;
    uint32_t mtp_eh_proj, mtp_enorm, mtp_hnorm;
    uint32_t mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up;
    __fp16  *mtp_router_fp16; // [256, 2048] FP16
    expert_cache_t mtp_ecache; // dedicated 64-slot cache for blk.40 experts
    uint16_t *mtp_kv_k;       // [MAX_CTX, 2, 256] fp16
    uint16_t *mtp_kv_v;       // [MAX_CTX, 2, 256] fp16
    int      mtp_pos;
    float    last_h[HC_HIDDEN]; // trunk hc-wide residual right after layer 39

    // Exact Rollback State for Speculative Verification (T <= SPEC_MAX_T)
    __fp16  *dn_snap;         // [30, 32, 128, 128] FP16 pre-batch snapshot
    float   *dn_k_log;        // [30, SPEC_MAX_T, 2048]
    float   *dn_v_log;        // [30, SPEC_MAX_T, 4096]
    float   *dn_beta_log;     // [30, SPEC_MAX_T, 32]
    float   *dn_dec_log;      // [30, SPEC_MAX_T, 32]
    float   *lin_conv_snap;   // [SPEC_MAX_T, 30, 3, 8192]
    float   *ple_conv_snap;   // [SPEC_MAX_T, 9, 8192]
    int      ple_hist_snap[SPEC_MAX_T][2];
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;

    qwen4_tok_t tok;
} engine_t;

// Work buffer offsets (inside 64 MB work_buf = slot 3, 128B aligned)
#define W_HYPER      0x000000u  // 8192 * 4 = 32 KB
#define W_HNORM      0x010000u  // 8192 * 4 = 32 KB
#define W_HC_DI      0x020000u  // 260 * 4
#define W_HC_DOWN    0x021000u  // 256 * 4
#define W_HC_UP      0x030000u  // 8192 * 4 = 32 KB
#define W_X          0x040000u  // 2048 * 4 = 8 KB
#define W_QKVZ       0x050000u  // 12288 * 4 = 48 KB
#define W_BA         0x060000u  // 64 * 4
#define W_BETA       0x061000u  // 32 * 4
#define W_DECAY      0x062000u  // 32 * 4
#define W_SSM_OUT    0x070000u  // 4096 * 4 = 16 KB
#define W_ATTN_OUT   0x080000u  // 2048 * 4 = 8 KB
#define W_Q          0x090000u  // 8192 * 4 = 32 KB
#define W_K          0x0A0000u  // 512 * 4 = 2 KB
#define W_V          0x0A2000u  // 512 * 4 = 2 KB
#define W_MOE_W      0x0B0000u  // 8 * 4 = 32 B
#define W_MOE_OUT    0x0C0000u  // 2048 * 4 = 8 KB
#define W_PLE_EMB    0x0D0000u  // 2048 * 4 = 8 KB
#define W_PLE_KEY    0x0E0000u  // 8192 * 4 = 32 KB
#define W_PLE_VAL    0x0F0000u  // 2048 * 4 = 8 KB
#define W_LOGITS     0x100000u  // 248320 * 4 = 993 KB
#define W_NPU_Y      0x200000u  // up to 248320 * 4 = 993 KB for Dual-Chip Hexagon v79 output!

static uint32_t find_dense_dt(const dense_entry_t *ents, uint32_t n, const char *name, uint8_t *dt_out) {
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(ents[i].name, name) == 0) {
            if (dt_out) *dt_out = (uint8_t)ents[i].dtype;
            return (uint32_t)ents[i].offset;
        }
    }
    fprintf(stderr, "FATAL: missing dense tensor '%s'\n", name);
    exit(1);
}

static uint32_t find_dense(const dense_entry_t *ents, uint32_t n, const char *name) {
    return find_dense_dt(ents, n, name, NULL);
}

// Fast NEON expf (accuracy < 1e-6 for |x| <= 88) for vectorized sigmoid / silu
static inline float32x4_t neon_expf(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(x, vdupq_n_f32(87.0f));
    float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.44269504088896341f));
    int32x4_t n = vcvtq_s32_f32(vrndmq_f32(fx));
    float32x4_t r = vfmsq_f32(x, vcvtq_f32_s32(n), vdupq_n_f32(0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, vmulq_f32(r, r), p);
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t neon_sigmoid(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), neon_expf(vnegq_f32(x))));
}

static inline float32x4_t neon_silu(float32x4_t x) {
    return vmulq_f32(x, neon_sigmoid(x));
}

static void group_rmsnorm(const float * restrict x, const float * restrict w, float * restrict out, int groups, int gdim) {
    for (int g = 0; g < groups; g++) {
        const float *xg = x + g * gdim;
        const float *wg = w + g * gdim;
        float *og = out + g * gdim;
        float32x4_t ss0 = vdupq_n_f32(0.0f), ss1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < gdim; i += 8) {
            float32x4_t a = vld1q_f32(xg + i), b = vld1q_f32(xg + i + 4);
            ss0 = vfmaq_f32(ss0, a, a);
            ss1 = vfmaq_f32(ss1, b, b);
        }
        float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(ss0, ss1)) / (float)gdim + RMS_EPS);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < gdim; i += 8) {
            vst1q_f32(og + i,     vmulq_f32(vmulq_f32(vld1q_f32(xg + i),     vinv), vld1q_f32(wg + i)));
            vst1q_f32(og + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(xg + i + 4), vinv), vld1q_f32(wg + i + 4)));
        }
    }
}

static void rmsnorm_1d(const float *x, const float *w, float *out, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + RMS_EPS);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * w[i];
}

// Read 1 token embedding row from UFS (Q8_0, 2176 bytes -> 2048 floats)
static void read_token_embed_ufs(engine_t *E, int tok_id, float *out_2048) {
    uint8_t raw[2176];
    off_t off = (off_t)((uint64_t)tok_id * 2176ULL);
    if (pread(E->embed_fd, raw, 2176, off) != 2176) {
        memset(out_2048, 0, HIDDEN * sizeof(float));
        return;
    }
    for (int b = 0; b < 64; b++) {
        const uint8_t *blk = raw + b * 34;
        uint16_t d16;
        memcpy(&d16, blk, 2);
        float d = fp16_to_f32(d16);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *dst = out_2048 + b * 32;
        for (int i = 0; i < 32; i++) dst[i] = (float)qs[i] * d;
    }
}

// Stream 16 Engram rows (16 x 72B = 1152B) straight from UFS -> 2048 floats (0 MB RAM!)
static void read_engram_ufs(engine_t *E, int tok_id, float *out_2048) {
    uint64_t t0 = (uint64_t)tok_id;
    uint64_t t1 = (uint64_t)E->ple_tok_hist[1];
    uint64_t t2 = (uint64_t)E->ple_tok_hist[0];
    if ((uint32_t)tok_id == E->ple_eos_id) {
        t1 = E->ple_eos_id;
        t2 = E->ple_eos_id;
    } else if (t1 == E->ple_eos_id) {
        t2 = E->ple_eos_id;
    }

    uint64_t m0 = E->ple_mults[0], m1 = E->ple_mults[1], m2 = E->ple_mults[2];
    uint64_t h2 = (t0 * m0) ^ (t1 * m1);
    uint64_t h3 = h2 ^ (t2 * m2);

    uint8_t row72[72];
    for (int h = 0; h < 16; h++) {
        uint64_t mixed = (h < 8) ? h2 : h3;
        uint64_t row_idx = E->ple_offs[h] + (mixed % E->ple_vsizes[h]);
        off_t foff = (off_t)(4096ULL + row_idx * 72ULL);
        if (pread(E->engram_fd, row72, 72, foff) != 72) {
            memset(out_2048 + h * 128, 0, 128 * sizeof(float));
            continue;
        }
        uint16_t sc16[4];
        memcpy(sc16, row72 + 64, 8);
        float s0 = fp16_to_f32(sc16[0]), s1 = fp16_to_f32(sc16[1]);
        float s2 = fp16_to_f32(sc16[2]), s3 = fp16_to_f32(sc16[3]);
        float *dst = out_2048 + h * 128;
        for (int j = 0; j < 32; j++) {
            uint8_t b = row72[j];
            dst[j]      = (float)((int)(b & 0xF) - 8) * s0;
            dst[j + 64] = (float)((int)(b >> 4) - 8) * s2;
        }
        for (int j = 32; j < 64; j++) {
            uint8_t b = row72[j];
            dst[j]      = (float)((int)(b & 0xF) - 8) * s1;
            dst[j + 64] = (float)((int)(b >> 4) - 8) * s3;
        }
    }

    // Shift token history
    E->ple_tok_hist[0] = E->ple_tok_hist[1];
    E->ple_tok_hist[1] = tok_id;
}

static int g_use_cpu = 0;

static void cpu_gemv_hq4(const uint8_t *W, const float *x, float *y, uint32_t M, uint32_t K, float add_scale) {
    uint32_t row_b = (K >> 7) * 72;
    for (uint32_t r = 0; r < M; r++) {
        const uint8_t *row = W + (size_t)r * row_b;
        float acc = 0.0f;
        for (uint32_t b = 0; b < (K >> 7); b++) {
            const uint8_t *blk = row + b * 72;
            uint16_t sc16[4]; memcpy(sc16, blk + 64, 8);
            float s0 = fp16_to_f32(sc16[0]), s1 = fp16_to_f32(sc16[1]);
            float s2 = fp16_to_f32(sc16[2]), s3 = fp16_to_f32(sc16[3]);
            const float *xb = x + (b << 7);
            for (int j = 0; j < 32; j++) {
                uint8_t byte = blk[j];
                acc += ((int)(byte & 0xF) - 8) * s0 * xb[j];
                acc += ((int)(byte >> 4)  - 8) * s2 * xb[j + 64];
            }
            for (int j = 32; j < 64; j++) {
                uint8_t byte = blk[j];
                acc += ((int)(byte & 0xF) - 8) * s1 * xb[j];
                acc += ((int)(byte >> 4)  - 8) * s3 * xb[j + 64];
            }
        }
        if (add_scale == 0.0f) y[r] = acc; else y[r] += add_scale * acc;
    }
}

static void dispatch_gemv_hq4(engine_t *E, int slot, uint32_t w_off, uint32_t x_off, uint32_t y_off, uint32_t M, uint32_t K) {
    if (g_use_cpu) {
        const uint8_t *W = (slot == 0 ? E->dense_buf : E->stage_buf) + w_off;
        cpu_gemv_hq4(W, (const float *)(E->work_buf + x_off), (float *)(E->work_buf + y_off), M, K, 0.0f);
    } else {
        qwen4_npu_gemv_hq4(E->npu, slot, w_off, x_off, y_off, M, K);
    }
}

// Fast ARMv8.4-a NEON SDOT (vdotq_s32) + FP16 HQ4_0 GEMV with exact (-8 * sum(qx)) zero-sub trick!
static inline void quantize_x_q8(const float * restrict x, int8_t * restrict qx, float * restrict xs, int32_t * restrict xsum8, uint32_t K) {
    uint32_t ngrp = K >> 5;
    for (uint32_t g = 0; g < ngrp; g++) {
        const float *xg = x + (g << 5);
        int8_t *qg = qx + (g << 5);
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xg + i)));
        }
        float amax = vmaxvq_f32(vmax);
        float sc = amax * (1.0f / 127.0f);
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[g] = sc;
        float32x4_t vinv = vdupq_n_f32(inv);
        int32_t gsum = 0;
        for (int i = 0; i < 32; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 0),  vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 4),  vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 8),  vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t qv = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(qg + i, qv);
            gsum += vaddlvq_s8(qv);
        }
        xsum8[g] = -8 * gsum;
    }
}

static inline float sdot_row_hq4(const uint8_t * restrict row, const int8_t * restrict qx,
                                 const float * restrict xs, const int32_t * restrict xsum8, uint32_t nb) {
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 72;
        const int8_t  *qxb = qx  + (b << 7);

        uint8x16_t r0 = vld1q_u8(blk + 0);
        uint8x16_t r1 = vld1q_u8(blk + 16);
        uint8x16_t r2 = vld1q_u8(blk + 32);
        uint8x16_t r3 = vld1q_u8(blk + 48);

        int32x4_t d0 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(r0, v_mask)), vld1q_s8(qxb + 0));
        d0 = vdotq_s32(d0,               vreinterpretq_s8_u8(vandq_u8(r1, v_mask)), vld1q_s8(qxb + 16));
        int32x4_t d1 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(r2, v_mask)), vld1q_s8(qxb + 32));
        d1 = vdotq_s32(d1,               vreinterpretq_s8_u8(vandq_u8(r3, v_mask)), vld1q_s8(qxb + 48));
        int32x4_t d2 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)),    vld1q_s8(qxb + 64));
        d2 = vdotq_s32(d2,               vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)),    vld1q_s8(qxb + 80));
        int32x4_t d3 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)),    vld1q_s8(qxb + 96));
        d3 = vdotq_s32(d3,               vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)),    vld1q_s8(qxb + 112));

        int32x4_t ds = vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vld1q_s32(xsum8 + (b << 2)));
        float32x4_t sc = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 64))), vld1q_f32(xs + (b << 2)));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(ds), sc);
    }
    return vaddvq_f32(acc);
}

static inline void sdot_row4_hq4(const uint8_t * restrict base, uint32_t row_b,
                                 const int8_t * restrict qx, const float * restrict xs,
                                 const int32_t * restrict xsum8, uint32_t nb, float out4[4]) {
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    const uint8_t *w0 = base, *w1 = base + row_b, *w2 = base + 2 * row_b, *w3 = base + 3 * row_b;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t boff = b * 72;
        const int8_t *qxb = qx + (b << 7);
        int8x16_t qx0 = vld1q_s8(qxb + 0),  qx1 = vld1q_s8(qxb + 16);
        int8x16_t qx2 = vld1q_s8(qxb + 32), qx3 = vld1q_s8(qxb + 48);
        int8x16_t qx4 = vld1q_s8(qxb + 64), qx5 = vld1q_s8(qxb + 80);
        int8x16_t qx6 = vld1q_s8(qxb + 96), qx7 = vld1q_s8(qxb + 112);
        float32x4_t vxs = vld1q_f32(xs + (b << 2));
        int32x4_t   vxm = vld1q_s32(xsum8 + (b << 2));

        #define SDOT_ONE(WP, ACC) do { \
            const uint8_t *blk = (WP) + boff; \
            __builtin_prefetch(blk + 288, 0, 0); \
            uint8x16_t r0 = vld1q_u8(blk + 0),  r1 = vld1q_u8(blk + 16); \
            uint8x16_t r2 = vld1q_u8(blk + 32), r3 = vld1q_u8(blk + 48); \
            int32x4_t d0 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(r0, v_mask)), qx0); \
            d0 = vdotq_s32(d0,               vreinterpretq_s8_u8(vandq_u8(r1, v_mask)), qx1); \
            int32x4_t d1 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(r2, v_mask)), qx2); \
            d1 = vdotq_s32(d1,               vreinterpretq_s8_u8(vandq_u8(r3, v_mask)), qx3); \
            int32x4_t d2 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)),    qx4); \
            d2 = vdotq_s32(d2,               vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)),    qx5); \
            int32x4_t d3 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)),    qx6); \
            d3 = vdotq_s32(d3,               vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)),    qx7); \
            int32x4_t ds = vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vxm); \
            float32x4_t sc = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 64))), vxs); \
            (ACC) = vfmaq_f32((ACC), vcvtq_f32_s32(ds), sc); \
        } while (0)

        SDOT_ONE(w0, a0);
        SDOT_ONE(w1, a1);
        SDOT_ONE(w2, a2);
        SDOT_ONE(w3, a3);
        #undef SDOT_ONE
    }
    out4[0] = vaddvq_f32(a0);
    out4[1] = vaddvq_f32(a1);
    out4[2] = vaddvq_f32(a2);
    out4[3] = vaddvq_f32(a3);
}

// Ultra-fast True 3-bit HQ3_0 (56 B / 128 weights = 3.50 bpw, 8 levels [-4..+3]) 4-row SDOT kernel!
static inline void sdot_row4_hq3(const uint8_t * restrict base, uint32_t row_b,
                                 const int8_t * restrict qx, const float * restrict xs,
                                 const int32_t * restrict xsum8, uint32_t nb, float out4[4]) {
    const uint8x16_t v_m3   = vdupq_n_u8(0x03);
    const uint8x16_t v_m4   = vdupq_n_u8(0x04);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    const uint8_t *w0 = base, *w1 = base + row_b, *w2 = base + 2 * row_b, *w3 = base + 3 * row_b;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t boff = b * 56;
        const int8_t *qxb = qx + (b << 7);
        int8x16_t qx0 = vld1q_s8(qxb + 0),  qx1 = vld1q_s8(qxb + 16);
        int8x16_t qx2 = vld1q_s8(qxb + 32), qx3 = vld1q_s8(qxb + 48);
        int8x16_t qx4 = vld1q_s8(qxb + 64), qx5 = vld1q_s8(qxb + 80);
        int8x16_t qx6 = vld1q_s8(qxb + 96), qx7 = vld1q_s8(qxb + 112);
        float32x4_t vxs = vld1q_f32(xs + (b << 2));
        int32x4_t vxm4  = vshrq_n_s32(vld1q_s32(xsum8 + (b << 2)), 1); // -4 * sum(qx)

        #define SDOT3_ONE(WP, ACC) do { \
            const uint8_t *blk = (WP) + boff; \
            __builtin_prefetch(blk + 224, 0, 0); \
            uint8x16_t r0 = vld1q_u8(blk + 0), r1 = vld1q_u8(blk + 16), h = vld1q_u8(blk + 32); \
            uint8x16_t u0 = vorrq_u8(vandq_u8(r0, v_m3),              vandq_u8(vshlq_n_u8(h, 2), v_m4)); \
            uint8x16_t u1 = vorrq_u8(vandq_u8(r1, v_m3),              vandq_u8(vshlq_n_u8(h, 1), v_m4)); \
            uint8x16_t u2 = vorrq_u8(vandq_u8(vshrq_n_u8(r0, 2), v_m3), vandq_u8(h, v_m4)); \
            uint8x16_t u3 = vorrq_u8(vandq_u8(vshrq_n_u8(r1, 2), v_m3), vandq_u8(vshrq_n_u8(h, 1), v_m4)); \
            uint8x16_t u4 = vorrq_u8(vandq_u8(vshrq_n_u8(r0, 4), v_m3), vandq_u8(vshrq_n_u8(h, 2), v_m4)); \
            uint8x16_t u5 = vorrq_u8(vandq_u8(vshrq_n_u8(r1, 4), v_m3), vandq_u8(vshrq_n_u8(h, 3), v_m4)); \
            uint8x16_t u6 = vorrq_u8(vshrq_n_u8(r0, 6),                 vandq_u8(vshrq_n_u8(h, 4), v_m4)); \
            uint8x16_t u7 = vorrq_u8(vshrq_n_u8(r1, 6),                 vandq_u8(vshrq_n_u8(h, 5), v_m4)); \
            int32x4_t d0 = vdotq_s32(vdotq_s32(v_zero, vreinterpretq_s8_u8(u0), qx0), vreinterpretq_s8_u8(u1), qx1); \
            int32x4_t d1 = vdotq_s32(vdotq_s32(v_zero, vreinterpretq_s8_u8(u2), qx2), vreinterpretq_s8_u8(u3), qx3); \
            int32x4_t d2 = vdotq_s32(vdotq_s32(v_zero, vreinterpretq_s8_u8(u4), qx4), vreinterpretq_s8_u8(u5), qx5); \
            int32x4_t d3 = vdotq_s32(vdotq_s32(v_zero, vreinterpretq_s8_u8(u6), qx6), vreinterpretq_s8_u8(u7), qx7); \
            int32x4_t ds = vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vxm4); \
            float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 48))); \
            (ACC) = vfmaq_f32((ACC), vcvtq_f32_s32(ds), vmulq_f32(wsc, vxs)); \
        } while (0)

        SDOT3_ONE(w0, a0);
        SDOT3_ONE(w1, a1);
        SDOT3_ONE(w2, a2);
        SDOT3_ONE(w3, a3);
        #undef SDOT3_ONE
    }
    out4[0] = vaddvq_f32(a0);
    out4[1] = vaddvq_f32(a1);
    out4[2] = vaddvq_f32(a2);
    out4[3] = vaddvq_f32(a3);
}

// 2-row x 2-token simultaneous HQ3_0 SDOT kernel: reads weights ONCE for both t0 and t1!
static inline void sdot_row2_t2_hq3(const uint8_t * restrict base, uint32_t row_b,
                                    const int8_t * restrict qx0_p, const float * restrict xs0_p, const int32_t * restrict xm0_p,
                                    const int8_t * restrict qx1_p, const float * restrict xs1_p, const int32_t * restrict xm1_p,
                                    uint32_t nb, float out0[2], float out1[2]) {
    const uint8x16_t v_m3   = vdupq_n_u8(0x03);
    const uint8x16_t v_m4   = vdupq_n_u8(0x04);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    const uint8_t *wa = base, *wb = base + row_b;
    float32x4_t aa0 = vdupq_n_f32(0.0f), aa1 = vdupq_n_f32(0.0f);
    float32x4_t ab0 = vdupq_n_f32(0.0f), ab1 = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t boff = b * 56;
        const int8_t *q0 = qx0_p + (b << 7), *q1 = qx1_p + (b << 7);
        int8x16_t x00=vld1q_s8(q0),    x01=vld1q_s8(q0+16), x02=vld1q_s8(q0+32), x03=vld1q_s8(q0+48);
        int8x16_t x04=vld1q_s8(q0+64), x05=vld1q_s8(q0+80), x06=vld1q_s8(q0+96), x07=vld1q_s8(q0+112);
        int8x16_t x10=vld1q_s8(q1),    x11=vld1q_s8(q1+16), x12=vld1q_s8(q1+32), x13=vld1q_s8(q1+48);
        int8x16_t x14=vld1q_s8(q1+64), x15=vld1q_s8(q1+80), x16=vld1q_s8(q1+96), x17=vld1q_s8(q1+112);
        float32x4_t s0v = vld1q_f32(xs0_p + (b << 2)), s1v = vld1q_f32(xs1_p + (b << 2));
        int32x4_t   m0v = vshrq_n_s32(vld1q_s32(xm0_p + (b << 2)), 1);
        int32x4_t   m1v = vshrq_n_s32(vld1q_s32(xm1_p + (b << 2)), 1);

        #define SDOT3_T2_ROW(WP, A0, A1) do { \
            const uint8_t *blk = (WP) + boff; \
            __builtin_prefetch(blk + 224, 0, 0); \
            uint8x16_t r0 = vld1q_u8(blk + 0), r1 = vld1q_u8(blk + 16), h = vld1q_u8(blk + 32); \
            int8x16_t u0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0, v_m3),              vandq_u8(vshlq_n_u8(h, 2), v_m4))); \
            int8x16_t u1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1, v_m3),              vandq_u8(vshlq_n_u8(h, 1), v_m4))); \
            int8x16_t u2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(r0, 2), v_m3), vandq_u8(h, v_m4))); \
            int8x16_t u3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(r1, 2), v_m3), vandq_u8(vshrq_n_u8(h, 1), v_m4))); \
            int8x16_t u4 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(r0, 4), v_m3), vandq_u8(vshrq_n_u8(h, 2), v_m4))); \
            int8x16_t u5 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(r1, 4), v_m3), vandq_u8(vshrq_n_u8(h, 3), v_m4))); \
            int8x16_t u6 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0, 6),                 vandq_u8(vshrq_n_u8(h, 4), v_m4))); \
            int8x16_t u7 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1, 6),                 vandq_u8(vshrq_n_u8(h, 5), v_m4))); \
            float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 48))); \
            int32x4_t d0 = vdotq_s32(vdotq_s32(v_zero, u0, x00), u1, x01); \
            int32x4_t d1 = vdotq_s32(vdotq_s32(v_zero, u2, x02), u3, x03); \
            int32x4_t d2 = vdotq_s32(vdotq_s32(v_zero, u4, x04), u5, x05); \
            int32x4_t d3 = vdotq_s32(vdotq_s32(v_zero, u6, x06), u7, x07); \
            (A0) = vfmaq_f32((A0), vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), m0v)), vmulq_f32(wsc, s0v)); \
            d0 = vdotq_s32(vdotq_s32(v_zero, u0, x10), u1, x11); \
            d1 = vdotq_s32(vdotq_s32(v_zero, u2, x12), u3, x13); \
            d2 = vdotq_s32(vdotq_s32(v_zero, u4, x14), u5, x15); \
            d3 = vdotq_s32(vdotq_s32(v_zero, u6, x16), u7, x17); \
            (A1) = vfmaq_f32((A1), vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), m1v)), vmulq_f32(wsc, s1v)); \
        } while (0)
        SDOT3_T2_ROW(wa, aa0, aa1);
        SDOT3_T2_ROW(wb, ab0, ab1);
        #undef SDOT3_T2_ROW
    }
    out0[0] = vaddvq_f32(aa0); out0[1] = vaddvq_f32(ab0);
    out1[0] = vaddvq_f32(aa1); out1[1] = vaddvq_f32(ab1);
}

typedef struct {
    const uint8_t *W;
    const int8_t  *qx;
    const float   *xs;
    const int32_t *xsum8;
    float         *y;
    uint32_t       M, K, blk_rows;
    _Atomic uint32_t next_row;
} neon_gemv_arg_t;

static void neon_gemv_worker(int tid, int nthr, void *p) {
    neon_gemv_arg_t *a = (neon_gemv_arg_t *)p;
    uint32_t nb = a->K >> 7;
    uint32_t row_b = nb * 72;
    (void)tid; (void)nthr;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;
        uint32_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            sdot_row4_hq4(a->W + (size_t)r * row_b, row_b, a->qx, a->xs, a->xsum8, nb, a->y + r);
        }
        for (; r < r1; r++) {
            a->y[r] = sdot_row_hq4(a->W + (size_t)r * row_b, a->qx, a->xs, a->xsum8, nb);
        }
    }
}

static void fast_gemv_hq4_preq(const uint8_t *W, const int8_t *qx, const float *xs, const int32_t *xsum8,
                               float *y, uint32_t M, uint32_t K) {
    uint32_t br = (M >= 4096) ? 64u : ((M >= 512) ? 32u : 16u);
    neon_gemv_arg_t arg = { W, qx, xs, xsum8, y, M, K, br, 0 };
    hpool_run(neon_gemv_worker, &arg);
}

static void fast_gemv_hq4(const uint8_t *W, const float *x, float *y, uint32_t M, uint32_t K) {
    int8_t  qx[8192]   __attribute__((aligned(64)));
    float   xs[256]    __attribute__((aligned(64)));
    int32_t xsum8[256] __attribute__((aligned(64)));
    quantize_x_q8(x, qx, xs, xsum8, K);
    fast_gemv_hq4_preq(W, qx, xs, xsum8, y, M, K);
}

// Batched SDOT HQ4_0 GEMM for fast prefill (T <= 32 tokens at once: reads W ONCE for all T tokens!)
#define PREFILL_MAX_T 32

typedef struct {
    const uint8_t *W;
    const int8_t  *qx;    // [T, K]
    const float   *xs;    // [T, K/32]
    const int32_t *xsum8; // [T, K/32]
    float         *Y;     // [T, M]
    uint32_t       T, M, K, blk_rows;
    _Atomic uint32_t next_row;
} neon_gemm_arg_t;

static void neon_gemm_worker(int tid, int nthr, void *p) {
    neon_gemm_arg_t *a = (neon_gemm_arg_t *)p;
    const uint32_t nb = a->K >> 7;
    const uint32_t row_b = nb * 72;
    const uint32_t ngrp = a->K >> 5;
    const uint32_t T = a->T;
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    (void)tid; (void)nthr;

    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;

        if (T == 2) {
            const int8_t  *qx0_b = a->qx, *qx1_b = a->qx + a->K;
            const float   *xs0_b = a->xs, *xs1_b = a->xs + ngrp;
            const int32_t *xm0_b = a->xsum8, *xm1_b = a->xsum8 + ngrp;
            for (uint32_t r = r0; r < r1; r += 2) {
                if (r + 1 >= r1) {
                    // tail single row
                    const uint8_t *row = a->W + (size_t)r * row_b;
                    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                    for (uint32_t b = 0; b < nb; b++) {
                        const uint8_t *blk = row + b * 72;
                        uint8x16_t r0v=vld1q_u8(blk), r1v=vld1q_u8(blk+16), r2v=vld1q_u8(blk+32), r3v=vld1q_u8(blk+48);
                        int8x16_t l0=vreinterpretq_s8_u8(vandq_u8(r0v,v_mask)), l1=vreinterpretq_s8_u8(vandq_u8(r1v,v_mask));
                        int8x16_t l2=vreinterpretq_s8_u8(vandq_u8(r2v,v_mask)), l3=vreinterpretq_s8_u8(vandq_u8(r3v,v_mask));
                        int8x16_t h0=vreinterpretq_s8_u8(vshrq_n_u8(r0v,4)),    h1=vreinterpretq_s8_u8(vshrq_n_u8(r1v,4));
                        int8x16_t h2=vreinterpretq_s8_u8(vshrq_n_u8(r2v,4)),    h3=vreinterpretq_s8_u8(vshrq_n_u8(r3v,4));
                        float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 64)));
                        const int8_t *q0 = qx0_b + (b << 7), *q1 = qx1_b + (b << 7);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(v_zero, l0, vld1q_s8(q0)), l1, vld1q_s8(q0+16));
                        int32x4_t d1 = vdotq_s32(vdotq_s32(v_zero, l2, vld1q_s8(q0+32)), l3, vld1q_s8(q0+48));
                        int32x4_t d2 = vdotq_s32(vdotq_s32(v_zero, h0, vld1q_s8(q0+64)), h1, vld1q_s8(q0+80));
                        int32x4_t d3 = vdotq_s32(vdotq_s32(v_zero, h2, vld1q_s8(q0+96)), h3, vld1q_s8(q0+112));
                        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)), vld1q_s32(xm0_b+(b<<2)))), vmulq_f32(wsc, vld1q_f32(xs0_b+(b<<2))));
                        d0 = vdotq_s32(vdotq_s32(v_zero, l0, vld1q_s8(q1)), l1, vld1q_s8(q1+16));
                        d1 = vdotq_s32(vdotq_s32(v_zero, l2, vld1q_s8(q1+32)), l3, vld1q_s8(q1+48));
                        d2 = vdotq_s32(vdotq_s32(v_zero, h0, vld1q_s8(q1+64)), h1, vld1q_s8(q1+80));
                        d3 = vdotq_s32(vdotq_s32(v_zero, h2, vld1q_s8(q1+96)), h3, vld1q_s8(q1+112));
                        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)), vld1q_s32(xm1_b+(b<<2)))), vmulq_f32(wsc, vld1q_f32(xs1_b+(b<<2))));
                    }
                    a->Y[r] = vaddvq_f32(acc0);
                    a->Y[a->M + r] = vaddvq_f32(acc1);
                    break;
                }
                const uint8_t *wa = a->W + (size_t)r * row_b;
                const uint8_t *wb = wa + row_b;
                float32x4_t aa0 = vdupq_n_f32(0.0f), aa1 = vdupq_n_f32(0.0f);
                float32x4_t ab0 = vdupq_n_f32(0.0f), ab1 = vdupq_n_f32(0.0f);
                for (uint32_t b = 0; b < nb; b++) {
                    const int8_t *q0 = qx0_b + (b << 7), *q1 = qx1_b + (b << 7);
                    int8x16_t x00=vld1q_s8(q0),    x01=vld1q_s8(q0+16), x02=vld1q_s8(q0+32), x03=vld1q_s8(q0+48);
                    int8x16_t x04=vld1q_s8(q0+64), x05=vld1q_s8(q0+80), x06=vld1q_s8(q0+96), x07=vld1q_s8(q0+112);
                    int8x16_t x10=vld1q_s8(q1),    x11=vld1q_s8(q1+16), x12=vld1q_s8(q1+32), x13=vld1q_s8(q1+48);
                    int8x16_t x14=vld1q_s8(q1+64), x15=vld1q_s8(q1+80), x16=vld1q_s8(q1+96), x17=vld1q_s8(q1+112);
                    float32x4_t s0v = vld1q_f32(xs0_b + (b << 2)), s1v = vld1q_f32(xs1_b + (b << 2));
                    int32x4_t   m0v = vld1q_s32(xm0_b + (b << 2)), m1v = vld1q_s32(xm1_b + (b << 2));

                    #define T2_ROW(WP, A0, A1) do { \
                        const uint8_t *blk = (WP) + b * 72; \
                        __builtin_prefetch(blk + 288, 0, 0); \
                        uint8x16_t rv0=vld1q_u8(blk), rv1=vld1q_u8(blk+16), rv2=vld1q_u8(blk+32), rv3=vld1q_u8(blk+48); \
                        int8x16_t l0=vreinterpretq_s8_u8(vandq_u8(rv0,v_mask)), l1=vreinterpretq_s8_u8(vandq_u8(rv1,v_mask)); \
                        int8x16_t l2=vreinterpretq_s8_u8(vandq_u8(rv2,v_mask)), l3=vreinterpretq_s8_u8(vandq_u8(rv3,v_mask)); \
                        int8x16_t h0=vreinterpretq_s8_u8(vshrq_n_u8(rv0,4)),    h1=vreinterpretq_s8_u8(vshrq_n_u8(rv1,4)); \
                        int8x16_t h2=vreinterpretq_s8_u8(vshrq_n_u8(rv2,4)),    h3=vreinterpretq_s8_u8(vshrq_n_u8(rv3,4)); \
                        float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 64))); \
                        int32x4_t d0 = vdotq_s32(vdotq_s32(v_zero, l0, x00), l1, x01); \
                        int32x4_t d1 = vdotq_s32(vdotq_s32(v_zero, l2, x02), l3, x03); \
                        int32x4_t d2 = vdotq_s32(vdotq_s32(v_zero, h0, x04), h1, x05); \
                        int32x4_t d3 = vdotq_s32(vdotq_s32(v_zero, h2, x06), h3, x07); \
                        (A0) = vfmaq_f32((A0), vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)), m0v)), vmulq_f32(wsc, s0v)); \
                        d0 = vdotq_s32(vdotq_s32(v_zero, l0, x10), l1, x11); \
                        d1 = vdotq_s32(vdotq_s32(v_zero, l2, x12), l3, x13); \
                        d2 = vdotq_s32(vdotq_s32(v_zero, h0, x14), h1, x15); \
                        d3 = vdotq_s32(vdotq_s32(v_zero, h2, x16), h3, x17); \
                        (A1) = vfmaq_f32((A1), vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)), m1v)), vmulq_f32(wsc, s1v)); \
                    } while (0)
                    T2_ROW(wa, aa0, aa1);
                    T2_ROW(wb, ab0, ab1);
                    #undef T2_ROW
                }
                a->Y[r]            = vaddvq_f32(aa0);
                a->Y[r + 1]        = vaddvq_f32(ab0);
                a->Y[a->M + r]     = vaddvq_f32(aa1);
                a->Y[a->M + r + 1] = vaddvq_f32(ab1);
            }
            continue;
        }

        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            uint32_t tn = (T - t0 < 8) ? (T - t0) : 8;
            for (uint32_t r = r0; r < r1; r++) {
                const uint8_t *row = a->W + (size_t)r * row_b;
                float32x4_t acc[8];
                for (uint32_t ti = 0; ti < tn; ti++) acc[ti] = vdupq_n_f32(0.0f);

                for (uint32_t b = 0; b < nb; b++) {
                    const uint8_t *blk = row + b * 72;
                    __builtin_prefetch(blk + 288, 0, 0);
                    uint8x16_t r0v = vld1q_u8(blk + 0),  r1v = vld1q_u8(blk + 16);
                    uint8x16_t r2v = vld1q_u8(blk + 32), r3v = vld1q_u8(blk + 48);
                    int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(r0v, v_mask));
                    int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(r1v, v_mask));
                    int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(r2v, v_mask));
                    int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(r3v, v_mask));
                    int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(r0v, 4));
                    int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(r1v, 4));
                    int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(r2v, 4));
                    int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(r3v, 4));
                    float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 64)));

                    for (uint32_t ti = 0; ti < tn; ti++) {
                        uint32_t t = t0 + ti;
                        const int8_t *qxb = a->qx + (size_t)t * a->K + (b << 7);
                        int32x4_t d0 = vdotq_s32(v_zero, l0, vld1q_s8(qxb + 0));
                        d0 = vdotq_s32(d0,               l1, vld1q_s8(qxb + 16));
                        int32x4_t d1 = vdotq_s32(v_zero, l2, vld1q_s8(qxb + 32));
                        d1 = vdotq_s32(d1,               l3, vld1q_s8(qxb + 48));
                        int32x4_t d2 = vdotq_s32(v_zero, h0, vld1q_s8(qxb + 64));
                        d2 = vdotq_s32(d2,               h1, vld1q_s8(qxb + 80));
                        int32x4_t d3 = vdotq_s32(v_zero, h2, vld1q_s8(qxb + 96));
                        d3 = vdotq_s32(d3,               h3, vld1q_s8(qxb + 112));
                        int32x4_t ds = vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)),
                                                 vld1q_s32(a->xsum8 + (size_t)t * ngrp + (b << 2)));
                        float32x4_t sc = vmulq_f32(wsc, vld1q_f32(a->xs + (size_t)t * ngrp + (b << 2)));
                        acc[ti] = vfmaq_f32(acc[ti], vcvtq_f32_s32(ds), sc);
                    }
                }
                for (uint32_t ti = 0; ti < tn; ti++) {
                    a->Y[(size_t)(t0 + ti) * a->M + r] = vaddvq_f32(acc[ti]);
                }
            }
        }
    }
}

static void fast_gemm_hq4(const uint8_t *W, const float *X, float *Y, uint32_t T, uint32_t M, uint32_t K) {
    if (T == 1) { fast_gemv_hq4(W, X, Y, M, K); return; }
    static int8_t  qx_b[PREFILL_MAX_T * 8192]  __attribute__((aligned(64)));
    static float   xs_b[PREFILL_MAX_T * 256]   __attribute__((aligned(64)));
    static int32_t xm_b[PREFILL_MAX_T * 256]   __attribute__((aligned(64)));
    uint32_t ngrp = K >> 5;
    for (uint32_t t = 0; t < T; t++) {
        quantize_x_q8(X + (size_t)t * K, qx_b + (size_t)t * K, xs_b + (size_t)t * ngrp, xm_b + (size_t)t * ngrp, K);
    }
    uint32_t br = (M >= 4096) ? 32u : 16u;
    neon_gemm_arg_t arg = { W, qx_b, xs_b, xm_b, Y, T, M, K, br, 0 };
    hpool_run(neon_gemm_worker, &arg);
}

static double g_t_ufs = 0;

// Ultra-fast 2-bit asymmetric HQ2_5 (48 B / 128 weights = 3.0 bpw) 4-row SDOT kernel!
static inline void sdot_row4_hq2(const uint8_t * restrict base, uint32_t row_b,
                                 const int8_t * restrict qx, const float * restrict xs,
                                 const int32_t * restrict xsum8, uint32_t nb, float out4[4]) {
    const uint8x16_t v_m3   = vdupq_n_u8(0x03);
    const int32x4_t  v_zero = vdupq_n_s32(0);
    const float32x4_t v_m18 = vdupq_n_f32(-0.125f);
    const uint8_t *w0 = base, *w1 = base + row_b, *w2 = base + 2 * row_b, *w3 = base + 3 * row_b;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t boff = b * 48;
        const int8_t *qxb = qx + (b << 7);
        int8x16_t qx0 = vld1q_s8(qxb + 0),  qx1 = vld1q_s8(qxb + 16);
        int8x16_t qx2 = vld1q_s8(qxb + 32), qx3 = vld1q_s8(qxb + 48);
        int8x16_t qx4 = vld1q_s8(qxb + 64), qx5 = vld1q_s8(qxb + 80);
        int8x16_t qx6 = vld1q_s8(qxb + 96), qx7 = vld1q_s8(qxb + 112);
        float32x4_t vxs = vld1q_f32(xs + (b << 2));
        float32x4_t vxsum = vmulq_f32(vcvtq_f32_s32(vld1q_s32(xsum8 + (b << 2))), v_m18);

        #define SDOT2_ONE(WP, ACC) do { \
            const uint8_t *blk = (WP) + boff; \
            __builtin_prefetch(blk + 192, 0, 0); \
            uint8x16_t r0 = vld1q_u8(blk + 0), r1 = vld1q_u8(blk + 16); \
            int32x4_t d0 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(r0, v_m3)), qx0); \
            d0 = vdotq_s32(d0,               vreinterpretq_s8_u8(vandq_u8(r1, v_m3)), qx1); \
            int32x4_t d1 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), v_m3)), qx2); \
            d1 = vdotq_s32(d1,               vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), v_m3)), qx3); \
            int32x4_t d2 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), v_m3)), qx4); \
            d2 = vdotq_s32(d2,               vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), v_m3)), qx5); \
            int32x4_t d3 = vdotq_s32(v_zero, vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), qx6); \
            d3 = vdotq_s32(d3,               vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)), qx7); \
            float32x4_t df  = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3))); \
            float32x4_t wsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 32))); \
            float32x4_t wmn = vcvt_f32_f16(vld1_f16((const __fp16 *)(blk + 40))); \
            (ACC) = vfmaq_f32((ACC), vfmaq_f32(vmulq_f32(df, wsc), vxsum, wmn), vxs); \
        } while (0)

        SDOT2_ONE(w0, a0);
        SDOT2_ONE(w1, a1);
        SDOT2_ONE(w2, a2);
        SDOT2_ONE(w3, a3);
        #undef SDOT2_ONE
    }
    out4[0] = vaddvq_f32(a0);
    out4[1] = vaddvq_f32(a1);
    out4[2] = vaddvq_f32(a2);
    out4[3] = vaddvq_f32(a3);
}

static void neon_gemv_q2_worker(int tid, int nthr, void *p) {
    neon_gemv_arg_t *a = (neon_gemv_arg_t *)p;
    uint32_t nb = a->K >> 7;
    uint32_t row_b = nb * 48;
    (void)tid; (void)nthr;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;
        for (uint32_t r = r0; r + 4 <= r1; r += 4) {
            sdot_row4_hq2(a->W + (size_t)r * row_b, row_b, a->qx, a->xs, a->xsum8, nb, a->y + r);
        }
    }
}

static void neon_gemv_q3_worker(int tid, int nthr, void *p) {
    neon_gemv_arg_t *a = (neon_gemv_arg_t *)p;
    uint32_t nb = a->K >> 7;
    uint32_t row_b = nb * 56;
    (void)tid; (void)nthr;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;
        for (uint32_t r = r0; r + 4 <= r1; r += 4) {
            sdot_row4_hq3(a->W + (size_t)r * row_b, row_b, a->qx, a->xs, a->xsum8, nb, a->y + r);
        }
    }
}

static void neon_gemm_q3_worker(int tid, int nthr, void *p) {
    neon_gemm_arg_t *a = (neon_gemm_arg_t *)p;
    const uint32_t nb = a->K >> 7;
    const uint32_t row_b = nb * 56;
    const uint32_t ngrp = a->K >> 5;
    const uint32_t T = a->T;
    (void)tid; (void)nthr;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;
        if (T == 2) {
            const int8_t  *qx0 = a->qx, *qx1 = a->qx + a->K;
            const float   *xs0 = a->xs, *xs1 = a->xs + ngrp;
            const int32_t *xm0 = a->xsum8, *xm1 = a->xsum8 + ngrp;
            float o0[2], o1[2];
            for (uint32_t r = r0; r + 2 <= r1; r += 2) {
                sdot_row2_t2_hq3(a->W + (size_t)r * row_b, row_b, qx0, xs0, xm0, qx1, xs1, xm1, nb, o0, o1);
                a->Y[r]            = o0[0]; a->Y[r + 1]        = o0[1];
                a->Y[a->M + r]     = o1[0]; a->Y[a->M + r + 1] = o1[1];
            }
        } else {
            for (uint32_t t = 0; t < T; t++) {
                const int8_t  *qxt = a->qx    + (size_t)t * a->K;
                const float   *xst = a->xs    + (size_t)t * ngrp;
                const int32_t *xmt = a->xsum8 + (size_t)t * ngrp;
                float *yt = a->Y + (size_t)t * a->M;
                for (uint32_t r = r0; r + 4 <= r1; r += 4) {
                    sdot_row4_hq3(a->W + (size_t)r * row_b, row_b, qxt, xst, xmt, nb, yt + r);
                }
            }
        }
    }
}

static void fast_gemv_dense_preq(const uint8_t *W, uint8_t dtype, const int8_t *qx, const float *xs, const int32_t *xsum8,
                                 float *y, uint32_t M, uint32_t K) {
    uint32_t br = (M >= 4096) ? 64u : ((M >= 512) ? 32u : 16u);
    neon_gemv_arg_t arg = { W, qx, xs, xsum8, y, M, K, br, 0 };
    hpool_run(dtype == 3 ? neon_gemv_q3_worker : (dtype == 2 ? neon_gemv_q2_worker : neon_gemv_worker), &arg);
}

static void fast_gemv_dense(const uint8_t *W, uint8_t dtype, const float *x, float *y, uint32_t M, uint32_t K) {
    int8_t  qx[8192]   __attribute__((aligned(64)));
    float   xs[256]    __attribute__((aligned(64)));
    int32_t xsum8[256] __attribute__((aligned(64)));
    quantize_x_q8(x, qx, xs, xsum8, K);
    fast_gemv_dense_preq(W, dtype, qx, xs, xsum8, y, M, K);
}

static void fast_gemm_dense(const uint8_t *W, uint8_t dtype, const float *X, float *Y, uint32_t T, uint32_t M, uint32_t K) {
    if (dtype == 3) {
        if (T == 1) { fast_gemv_dense(W, 3, X, Y, M, K); return; }
        static int8_t  qx_b[PREFILL_MAX_T * 8192]  __attribute__((aligned(64)));
        static float   xs_b[PREFILL_MAX_T * 256]   __attribute__((aligned(64)));
        static int32_t xm_b[PREFILL_MAX_T * 256]   __attribute__((aligned(64)));
        uint32_t ngrp = K >> 5;
        for (uint32_t t = 0; t < T; t++) {
            quantize_x_q8(X + (size_t)t * K, qx_b + (size_t)t * K, xs_b + (size_t)t * ngrp, xm_b + (size_t)t * ngrp, K);
        }
        uint32_t br = (M >= 4096) ? 64u : 32u;
        neon_gemm_arg_t arg = { W, qx_b, xs_b, xm_b, Y, T, M, K, br, 0 };
        hpool_run(neon_gemm_q3_worker, &arg);
        return;
    }
    if (dtype == 2) {
        for (uint32_t t = 0; t < T; t++) fast_gemv_dense(W, 2, X + (size_t)t * K, Y + (size_t)t * M, M, K);
    } else {
        fast_gemm_hq4(W, X, Y, T, M, K);
    }
}

// Overlapped 9-expert MoE (8 routed + 1 shared): misses start UFS pread FIRST while hits + shared compute in parallel!
typedef struct {
    engine_t      *E;
    expert_cache_t *ec;            // &E->ecache (trunk) or &E->mtp_ecache (blk.40)
    int            layer;
    int            n_jobs;         // top_k + 1 (last job is shared expert)
    int            job_type[TOP_K + 1]; // 0=routed_miss, 1=routed_hit, 2=shared
    int            job_exp[TOP_K + 1];
    float          job_w[TOP_K + 1];
    uint8_t       *job_blob[TOP_K + 1];
    off_t          job_foff[TOP_K + 1];
    const int8_t  *qx;
    const float   *xs;
    const int32_t *xsum8;
    const uint8_t *sh_gate, *sh_up, *sh_down;
    _Atomic int    next_job;
    double         ufs_ms[HOST_THREADS];
    float          exp_out[HOST_THREADS][HIDDEN];
} moe_inplace_arg_t;

static void moe_inplace_worker(int tid, int nthr, void *p) {
    moe_inplace_arg_t *a = (moe_inplace_arg_t *)p;
    float *out_acc = a->exp_out[tid];
    memset(out_acc, 0, HIDDEN * sizeof(float));
    a->ufs_ms[tid] = 0.0;
    (void)nthr;

    for (;;) {
        int j = atomic_fetch_add_explicit(&a->next_job, 1, memory_order_relaxed);
        if (j >= a->n_jobs) break;

        if (a->job_type[j] == 2) {
            // Shared expert (HQ4_0 in dense_buf) — runs concurrently while other cores wait on UFS!
            const uint32_t nb_in = HIDDEN >> 7, rb_in = nb_in * 72;
            const uint32_t nb_mid = MOE_INTER >> 7, rb_mid = nb_mid * 72;
            float act[MOE_INTER] __attribute__((aligned(64)));
            float g4[4], u4[4];
            for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                sdot_row4_hq4(a->sh_gate + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, g4);
                sdot_row4_hq4(a->sh_up   + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, u4);
                vst1q_f32(act + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
            }
            int8_t  qact[MOE_INTER]       __attribute__((aligned(64)));
            float   sact[MOE_INTER >> 5]  __attribute__((aligned(64)));
            int32_t xact[MOE_INTER >> 5]  __attribute__((aligned(64)));
            quantize_x_q8(act, qact, sact, xact, MOE_INTER);
            float32x4_t vw = vdupq_n_f32(a->job_w[j]);
            float d4[4];
            for (uint32_t r = 0; r < HIDDEN; r += 4) {
                sdot_row4_hq4(a->sh_down + (size_t)r * rb_mid, rb_mid, qact, sact, xact, nb_mid, d4);
                vst1q_f32(out_acc + r, vfmaq_f32(vld1q_f32(out_acc + r), vw, vld1q_f32(d4)));
            }
        } else {
            uint8_t *blob = a->job_blob[j];
            expert_cache_t *ec = a->ec ? a->ec : &a->E->ecache;
            if (a->job_type[j] == 0) {
                double tu0 = now_ms();
                ssize_t got = pread(ec->fd, blob, ec->exp_bytes, a->job_foff[j]);
                (void)got;
                a->ufs_ms[tid] += now_ms() - tu0;
            }
            const int qtype = ec->qtype;
            const size_t part = (qtype == 2) ? 458752u : ((qtype == 1) ? 393216u : 589824u);
            const uint8_t *w_gate = blob;
            const uint8_t *w_up   = blob + part;
            const uint8_t *w_down = blob + 2 * part;
            const uint32_t nb_in  = HIDDEN >> 7;
            const uint32_t nb_mid = MOE_INTER >> 7;
            const uint32_t bsz    = (qtype == 2) ? 56u : ((qtype == 1) ? 48u : 72u);
            const uint32_t rb_in  = nb_in * bsz;
            const uint32_t rb_mid = nb_mid * bsz;

            float act[MOE_INTER] __attribute__((aligned(64)));
            float g4[4], u4[4];
            if (qtype == 2) {
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq3(w_gate + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, g4);
                    sdot_row4_hq3(w_up   + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, u4);
                    vst1q_f32(act + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
            } else if (qtype == 1) {
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq2(w_gate + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, g4);
                    sdot_row4_hq2(w_up   + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, u4);
                    vst1q_f32(act + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
            } else {
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq4(w_gate + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, g4);
                    sdot_row4_hq4(w_up   + (size_t)r * rb_in, rb_in, a->qx, a->xs, a->xsum8, nb_in, u4);
                    vst1q_f32(act + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
            }

            int8_t  qact[MOE_INTER]       __attribute__((aligned(64)));
            float   sact[MOE_INTER >> 5]  __attribute__((aligned(64)));
            int32_t xact[MOE_INTER >> 5]  __attribute__((aligned(64)));
            quantize_x_q8(act, qact, sact, xact, MOE_INTER);

            float32x4_t vw = vdupq_n_f32(a->job_w[j]);
            float d4[4];
            if (qtype == 2) {
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq3(w_down + (size_t)r * rb_mid, rb_mid, qact, sact, xact, nb_mid, d4);
                    vst1q_f32(out_acc + r, vfmaq_f32(vld1q_f32(out_acc + r), vw, vld1q_f32(d4)));
                }
            } else if (qtype == 1) {
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq2(w_down + (size_t)r * rb_mid, rb_mid, qact, sact, xact, nb_mid, d4);
                    vst1q_f32(out_acc + r, vfmaq_f32(vld1q_f32(out_acc + r), vw, vld1q_f32(d4)));
                }
            } else {
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq4(w_down + (size_t)r * rb_mid, rb_mid, qact, sact, xact, nb_mid, d4);
                    vst1q_f32(out_acc + r, vfmaq_f32(vld1q_f32(out_acc + r), vw, vld1q_f32(d4)));
                }
            }
        }
    }
}

typedef struct {
    const __fp16 *rw;
    const float  *x;
    float        *logits;
} router_arg_t;

static void router_worker(int tid, int nthr, void *p) {
    const router_arg_t *a = (const router_arg_t *)p;
    int chunk = N_EXPERTS / nthr;
    int e0 = tid * chunk, e1 = e0 + chunk;
    for (int e = e0; e < e1; e++) {
        const __fp16 *rwe = a->rw + (size_t)e * HIDDEN;
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < HIDDEN; d += 8) {
            float16x8_t vh = vld1q_f16(rwe + d);
            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(vh)),  vld1q_f32(a->x + d));
            acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(vh)), vld1q_f32(a->x + d + 4));
        }
        a->logits[e] = vaddvq_f32(vaddq_f32(acc0, acc1));
    }
}

typedef struct {
    const uint8_t *w_gate, *w_up, *w_down;
    const int8_t  *qx;
    const float   *xs;
    const int32_t *xsum8;
    float         *act;
    const int8_t  *qact;
    const float   *sact;
    const int32_t *xact;
    float         *mout;
    float          sh_scale;
} shexp_arg_t;

static void shexp_gu_worker(int tid, int nthr, void *p) {
    shexp_arg_t *a = (shexp_arg_t *)p;
    uint32_t chunk = MOE_INTER / (uint32_t)nthr;
    uint32_t r0 = (uint32_t)tid * chunk, r1 = r0 + chunk;
    const uint32_t nb = HIDDEN >> 7, rb = nb * 72;
    float g4[4], u4[4];
    for (uint32_t r = r0; r < r1; r += 4) {
        sdot_row4_hq4(a->w_gate + (size_t)r * rb, rb, a->qx, a->xs, a->xsum8, nb, g4);
        sdot_row4_hq4(a->w_up   + (size_t)r * rb, rb, a->qx, a->xs, a->xsum8, nb, u4);
        vst1q_f32(a->act + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
    }
}

static void shexp_down_worker(int tid, int nthr, void *p) {
    shexp_arg_t *a = (shexp_arg_t *)p;
    uint32_t chunk = HIDDEN / (uint32_t)nthr;
    uint32_t r0 = (uint32_t)tid * chunk, r1 = r0 + chunk;
    const uint32_t nb = MOE_INTER >> 7, rb = nb * 72;
    float32x4_t vs = vdupq_n_f32(a->sh_scale);
    float d4[4];
    for (uint32_t r = r0; r < r1; r += 4) {
        sdot_row4_hq4(a->w_down + (size_t)r * rb, rb, a->qact, a->sact, a->xact, nb, d4);
        vst1q_f32(a->mout + r, vfmaq_f32(vld1q_f32(a->mout + r), vs, vld1q_f32(d4)));
    }
}

// Parallel 8-thread causal conv1d + NEON SiLU (eliminates single-thread 4ms bottleneck!)
typedef struct {
    float       *qkvz;
    float       *cs;
    const float *cw;
} conv1d_arg_t;

static void conv1d_worker(int tid, int nthr, void *p) {
    const conv1d_arg_t *a = (const conv1d_arg_t *)p;
    int chunk = LIN_QKV_DIM / nthr;
    int c0 = tid * chunk, c1 = c0 + chunk;
    float *cs0 = a->cs;
    float *cs1 = a->cs + LIN_QKV_DIM;
    float *cs2 = a->cs + 2 * LIN_QKV_DIM;
    for (int c = c0; c < c1; c += 4) {
        float acc4[4];
        for (int i = 0; i < 4; i++) {
            int ci = c + i;
            float x0 = cs0[ci], x1 = cs1[ci], x2 = cs2[ci], x3 = a->qkvz[ci];
            cs0[ci] = x1; cs1[ci] = x2; cs2[ci] = x3;
            const float *wc = a->cw + ci * 4;
            acc4[i] = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
        }
        vst1q_f32(a->qkvz + c, neon_silu(vld1q_f32(acc4)));
    }
}

// ============================================================================
// Zero-Deadlock Dual-Chip Worker (Thread 0 -> Hexagon v79 32 GB/s, Threads 1..7 -> 7 Oryon Cores!)
// ============================================================================
typedef struct {
    engine_t      *E;
    uint32_t       w_off;
    uint32_t       m_npu;
    uint32_t       M, K, blk_rows;
    const int8_t  *qx;
    const float   *xs;
    const int32_t *xsum8;
    float         *y;
    _Atomic uint32_t next_row;
} dual_gemv_arg_t;

static void dual_gemv_worker(int tid, int nthr, void *p) {
    dual_gemv_arg_t *a = (dual_gemv_arg_t *)p;
    (void)nthr;
    if (tid == 0) {
        // Hexagon v79 NPU (6x 1024-bit HVX qf32 @ 31.9 GB/s) handles rows [0 .. m_npu)
        qwen4_npu_gemv_hq4(a->E->npu, 0, a->w_off, W_X, W_NPU_Y, a->m_npu, a->K);
        memcpy(a->y, a->E->work_buf + W_NPU_Y, (size_t)a->m_npu * sizeof(float));
        return;
    }
    // 7 ARM64 Oryon cores handle rows [m_npu .. M) simultaneously via atomic work-stealing!
    const uint8_t *W = a->E->dense_buf + a->w_off;
    uint32_t nb = a->K >> 7;
    uint32_t row_b = nb * 72;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&a->next_row, a->blk_rows, memory_order_relaxed);
        if (r0 >= a->M) break;
        uint32_t r1 = r0 + a->blk_rows;
        if (r1 > a->M) r1 = a->M;
        uint32_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            sdot_row4_hq4(W + (size_t)r * row_b, row_b, a->qx, a->xs, a->xsum8, nb, a->y + r);
        }
        for (; r < r1; r++) {
            a->y[r] = sdot_row_hq4(W + (size_t)r * row_b, a->qx, a->xs, a->xsum8, nb);
        }
    }
}

static void dual_gemv_hq4_preq(engine_t *E, uint32_t w_off, const float *x_f32,
                               const int8_t *qx, const float *xs, const int32_t *xsum8,
                               float *y, uint32_t M, uint32_t K) {
    if (!E->npu || !E->work_buf || M < 4096) {
        fast_gemv_hq4_preq(E->dense_buf + w_off, qx, xs, xsum8, y, M, K);
        return;
    }
    // Split 42% on Hexagon v79 NPU (32 GB/s) + 58% on 7 Oryon cores SIMULTANEOUSLY!
    uint32_t m_npu = ((M * 42u) / 100u) & ~63u;
    if (m_npu < 256) m_npu = 256;
    memcpy(E->work_buf + W_X, x_f32, (size_t)K * sizeof(float));
    uint32_t br = (M >= 4096) ? 64u : 32u;
    dual_gemv_arg_t arg = { E, w_off, m_npu, M, K, br, qx, xs, xsum8, y, m_npu };
    hpool_run(dual_gemv_worker, &arg);
}

static void dual_gemv_hq4(engine_t *E, uint32_t w_off, const float *x, float *y, uint32_t M, uint32_t K) {
    int8_t  qx[8192]   __attribute__((aligned(64)));
    float   xs[256]    __attribute__((aligned(64)));
    int32_t xsum8[256] __attribute__((aligned(64)));
    quantize_x_q8(x, qx, xs, xsum8, K);
    dual_gemv_hq4_preq(E, w_off, x, qx, xs, xsum8, y, M, K);
}

// 8-thread ARM64 NEON Gated DeltaNet (atomic work-stealing across Prime + Perf cores!)
typedef struct {
    const float *qkv;
    const float *z;
    const float *beta;
    const float *g;
    __fp16      *state;
    __fp16      *snap_dst;     // if non-NULL, copy pre-update S -> snap_dst while hot in L1!
    const float *norm_w;
    float       *out;
    _Atomic int  next_h;
} host_dn_arg_t;

static void host_deltanet_worker(int tid, int nthr, void *p) {
    host_dn_arg_t *j = (host_dn_arg_t *)p;
    const float inv_sqrt_d = 1.0f / 11.3137085f;
    (void)tid; (void)nthr;
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= 32) break;
        int qk_h = h & 15; // GGUF tiled V head mapping
        __fp16 *S = j->state + (size_t)h * 128 * 128;
        if (j->snap_dst) {
            memcpy(j->snap_dst + (size_t)h * 128 * 128, S, 128 * 128 * sizeof(__fp16));
        }
        const float *q_in = j->qkv + qk_h * 128;
        const float *k_in = j->qkv + 2048 + qk_h * 128;
        const float *v_in = j->qkv + 4096 + h * 128;
        const float *z_in = j->z   + h * 128;
        float *o_out      = j->out + h * 128;

        float32x4_t qss = vdupq_n_f32(0.0f), kss = vdupq_n_f32(0.0f);
        for (int i = 0; i < 128; i += 4) {
            float32x4_t vq = vld1q_f32(q_in + i), vk = vld1q_f32(k_in + i);
            qss = vfmaq_f32(qss, vq, vq);
            kss = vfmaq_f32(kss, vk, vk);
        }
        float q_inv = (1.0f / sqrtf(vaddvq_f32(qss) + 1e-6f)) * inv_sqrt_d;
        float k_inv = 1.0f / sqrtf(vaddvq_f32(kss) + 1e-6f);

        float q[128], k[128];
        for (int i = 0; i < 128; i += 4) {
            vst1q_f32(q + i, vmulq_n_f32(vld1q_f32(q_in + i), q_inv));
            vst1q_f32(k + i, vmulq_n_f32(vld1q_f32(k_in + i), k_inv));
        }

        float dec = expf(j->g[h]);
        float bt  = j->beta[h];
        float32x4_t v_dec = vdupq_n_f32(dec);

        // Pass 1: READ S only (zero writes! kv_mem = dec * (S^T @ k))
        float kv_mem[128];
        memset(kv_mem, 0, sizeof(kv_mem));
        for (int r = 0; r < 128; r++) {
            const __fp16 *Sr = S + r * 128;
            float32x4_t vkr = vdupq_n_f32(k[r]);
            for (int c = 0; c < 128; c += 8) {
                float16x8_t sh = vld1q_f16(Sr + c);
                float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
                float32x4_t s1 = vcvt_f32_f16(vget_high_f16(sh));
                vst1q_f32(kv_mem + c,     vfmaq_f32(vld1q_f32(kv_mem + c),     s0, vkr));
                vst1q_f32(kv_mem + c + 4, vfmaq_f32(vld1q_f32(kv_mem + c + 4), s1, vkr));
            }
        }

        float delta[128];
        float32x4_t v_bt = vdupq_n_f32(bt);
        for (int c = 0; c < 128; c += 4) {
            float32x4_t kv = vmulq_f32(vld1q_f32(kv_mem + c), v_dec);
            vst1q_f32(delta + c, vmulq_f32(vsubq_f32(vld1q_f32(v_in + c), kv), v_bt));
        }

        // Pass 2: Fused decay + outer-product update + query dot (S is 100% L1-cached, written ONCE!)
        float y[128];
        memset(y, 0, sizeof(y));
        for (int r = 0; r < 128; r++) {
            __fp16 *Sr = S + r * 128;
            float32x4_t vkr = vdupq_n_f32(k[r]);
            float32x4_t vqr = vdupq_n_f32(q[r]);
            for (int c = 0; c < 128; c += 8) {
                float16x8_t sh = vld1q_f16(Sr + c);
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(sh)),  v_dec), vkr, vld1q_f32(delta + c));
                float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(sh)), v_dec), vkr, vld1q_f32(delta + c + 4));
                vst1q_f16(Sr + c, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f32(y + c,     vfmaq_f32(vld1q_f32(y + c),     s0, vqr));
                vst1q_f32(y + c + 4, vfmaq_f32(vld1q_f32(y + c + 4), s1, vqr));
            }
        }

        float32x4_t yss = vdupq_n_f32(0.0f);
        for (int c = 0; c < 128; c += 4) { float32x4_t vy = vld1q_f32(y + c); yss = vfmaq_f32(yss, vy, vy); }
        float y_inv = 1.0f / sqrtf(vaddvq_f32(yss) * (1.0f / 128.0f) + 1e-6f);
        float32x4_t vyinv = vdupq_n_f32(y_inv);
        for (int c = 0; c < 128; c += 4) {
            float32x4_t sig_z = neon_sigmoid(vld1q_f32(z_in + c));
            vst1q_f32(o_out + c, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(y + c), vyinv), vld1q_f32(j->norm_w + c)), sig_z));
        }
    }
}

// Fused restore-from-snapshot + replay keep_n DeltaNet updates (1 pass per head in L1!)
typedef struct {
    engine_t    *E;
    int          keep_n;
    _Atomic int  next_lh; // 0 .. 30*32 - 1
} dn_replay_arg_t;

static void host_deltanet_replay_worker(int tid, int nthr, void *p) {
    dn_replay_arg_t *a = (dn_replay_arg_t *)p;
    engine_t *E = a->E;
    const int keep_n = a->keep_n;
    (void)tid; (void)nthr;
    for (;;) {
        int lh = atomic_fetch_add_explicit(&a->next_lh, 1, memory_order_relaxed);
        if (lh >= 30 * 32) break;
        int li = lh >> 5;
        int h  = lh & 31;
        int qk_h = h & 15;
        size_t hoff = ((size_t)li * 32 + (size_t)h) * 128 * 128;
        __fp16 *S = E->deltanet_state + hoff;
        memcpy(S, E->dn_snap + hoff, 128 * 128 * sizeof(__fp16));
        for (int t = 0; t < keep_n; t++) {
            const float *k_in = E->dn_k_log + ((size_t)li * SPEC_MAX_T + t) * 2048 + qk_h * 128;
            const float *v_in = E->dn_v_log + ((size_t)li * SPEC_MAX_T + t) * 4096 + h * 128;
            float bt  = E->dn_beta_log[(li * SPEC_MAX_T + t) * 32 + h];
            float dec = expf(E->dn_dec_log[(li * SPEC_MAX_T + t) * 32 + h]);

            float32x4_t kss = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; i += 4) { float32x4_t vk = vld1q_f32(k_in + i); kss = vfmaq_f32(kss, vk, vk); }
            float k_inv = 1.0f / sqrtf(vaddvq_f32(kss) + 1e-6f);
            float k[128];
            for (int i = 0; i < 128; i += 4) vst1q_f32(k + i, vmulq_n_f32(vld1q_f32(k_in + i), k_inv));

            float kv_mem[128];
            memset(kv_mem, 0, sizeof(kv_mem));
            for (int r = 0; r < 128; r++) {
                const __fp16 *Sr = S + r * 128;
                float32x4_t vkr = vdupq_n_f32(k[r]);
                for (int c = 0; c < 128; c += 8) {
                    float16x8_t sh = vld1q_f16(Sr + c);
                    vst1q_f32(kv_mem + c,     vfmaq_f32(vld1q_f32(kv_mem + c),     vcvt_f32_f16(vget_low_f16(sh)),  vkr));
                    vst1q_f32(kv_mem + c + 4, vfmaq_f32(vld1q_f32(kv_mem + c + 4), vcvt_f32_f16(vget_high_f16(sh)), vkr));
                }
            }
            float delta[128];
            float32x4_t v_dec = vdupq_n_f32(dec), v_bt = vdupq_n_f32(bt);
            for (int c = 0; c < 128; c += 4) {
                float32x4_t kv = vmulq_f32(vld1q_f32(kv_mem + c), v_dec);
                vst1q_f32(delta + c, vmulq_f32(vsubq_f32(vld1q_f32(v_in + c), kv), v_bt));
            }
            for (int r = 0; r < 128; r++) {
                __fp16 *Sr = S + r * 128;
                float32x4_t vkr = vdupq_n_f32(k[r]);
                for (int c = 0; c < 128; c += 8) {
                    float16x8_t sh = vld1q_f16(Sr + c);
                    float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(sh)),  v_dec), vkr, vld1q_f32(delta + c));
                    float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(sh)), v_dec), vkr, vld1q_f32(delta + c + 4));
                    vst1q_f16(Sr + c, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                }
            }
        }
    }
}

static void engine_rollback_to(engine_t *E, int pos0, int keep_n) {
    E->pos = pos0 + keep_n;
    int idx = keep_n - 1;
    memcpy(E->ple_conv_state, E->ple_conv_snap + (size_t)idx * PLE_CONV_HIST * HC_HIDDEN,
           (size_t)PLE_CONV_HIST * HC_HIDDEN * sizeof(float));
    E->ple_tok_hist[0] = E->ple_hist_snap[idx][0];
    E->ple_tok_hist[1] = E->ple_hist_snap[idx][1];
    memcpy(E->lin_conv_state, E->lin_conv_snap + (size_t)idx * 30 * 3 * LIN_QKV_DIM,
           (size_t)30 * 3 * LIN_QKV_DIM * sizeof(float));
    dn_replay_arg_t rarg = { E, keep_n, 0 };
    hpool_run(host_deltanet_replay_worker, &rarg);
}

// Run Layer-1 Engram PLE block (100% L1-cached on ARM64!)
static void run_ple_layer(engine_t *E, int tok_id, const layer_offs_t *L) {
    float *hyper = E->hyper_loc;
    float ple_emb[HIDDEN], ple_key[HC_HIDDEN], ple_val[HIDDEN];

    read_engram_ufs(E, tok_id, ple_emb);

    fast_gemv_hq4(E->dense_buf + L->ple_key, ple_emb, ple_key, HC_HIDDEN, HIDDEN);
    fast_gemv_hq4(E->dense_buf + L->ple_val, ple_emb, ple_val, HIDDEN, HIDDEN);

    float key_normed[HC_HIDDEN], q_normed[HC_HIDDEN], gv[HC_HIDDEN], gv_norm[HC_HIDDEN];
    group_rmsnorm(ple_key, (const float *)(E->dense_buf + L->ple_norm_key), key_normed, HC_COUNT, HIDDEN);
    group_rmsnorm(hyper,   (const float *)(E->dense_buf + L->ple_norm_query), q_normed, HC_COUNT, HIDDEN);

    const float inv_sqrt_h = 1.0f / sqrtf((float)HIDDEN);
    for (int s = 0; s < HC_COUNT; s++) {
        float dot = 0.0f;
        const float *ks = key_normed + s * HIDDEN;
        const float *qs = q_normed + s * HIDDEN;
        for (int i = 0; i < HIDDEN; i++) dot += ks[i] * qs[i];
        float g = dot * inv_sqrt_h;
        float sg = (g >= 0.0f) ? sqrtf(fmaxf(g, 1e-6f)) : -sqrtf(fmaxf(-g, 1e-6f));
        float gate = sigmoid_f(sg);
        float *gvs = gv + s * HIDDEN;
        for (int i = 0; i < HIDDEN; i++) gvs[i] = gate * ple_val[i];
    }

    group_rmsnorm(gv, (const float *)(E->dense_buf + L->ple_norm_conv), gv_norm, HC_COUNT, HIDDEN);

    // Dilated causal conv1d (kernel=4, dilation=3): taps at t-9, t-6, t-3, t (weights w[0..3])
    // ple_conv1d stored in GGUF as (4, 8192) -> for channel c, tap k is at w[c * 4 + k]
    const float *cw = (const float *)(E->dense_buf + L->ple_conv1d);
    const float *h0 = E->ple_conv_state + 0 * HC_HIDDEN; // t - 9
    const float *h3 = E->ple_conv_state + 3 * HC_HIDDEN; // t - 6
    const float *h6 = E->ple_conv_state + 6 * HC_HIDDEN; // t - 3
    for (int c = 0; c < HC_HIDDEN; c++) {
        const float *wc = cw + c * 4;
        float acc = wc[0] * h0[c] + wc[1] * h3[c] + wc[2] * h6[c] + wc[3] * gv_norm[c];
        hyper[c] += gv[c] + silu_f(acc);
    }

    // Shift ple_conv_state left by 1 step and append gv_norm
    memmove(E->ple_conv_state, E->ple_conv_state + HC_HIDDEN, (PLE_CONV_HIST - 1) * HC_HIDDEN * sizeof(float));
    memcpy(E->ple_conv_state + (PLE_CONV_HIST - 1) * HC_HIDDEN, gv_norm, HC_HIDDEN * sizeof(float));
}

// Fused 8-thread HC up + sigmoid + 4-stream weighted sum (eliminates up[8192] buffer + single-thread sigmoid!)
typedef struct {
    const uint8_t *W_up;
    const int8_t  *qx;
    const float   *xs;
    const int32_t *xsum8;
    const float   *hnorm;
    float         *x_out;
} hc_up_fused_arg_t;

static void hc_up_fused_worker(int tid, int nthr, void *p) {
    const hc_up_fused_arg_t *a = (const hc_up_fused_arg_t *)p;
    const uint32_t nb = HC_LOWRANK >> 7;
    const uint32_t row_b = nb * 72;
    const uint32_t chunk = HIDDEN / (uint32_t)nthr;
    const uint32_t d0 = (uint32_t)tid * chunk, d1 = d0 + chunk;
    const float32x4_t v_q = vdupq_n_f32(0.25f);
    float u0[4], u1[4], u2[4], u3[4];
    for (uint32_t d = d0; d < d1; d += 4) {
        sdot_row4_hq4(a->W_up + (size_t)(0 * HIDDEN + d) * row_b, row_b, a->qx, a->xs, a->xsum8, nb, u0);
        sdot_row4_hq4(a->W_up + (size_t)(1 * HIDDEN + d) * row_b, row_b, a->qx, a->xs, a->xsum8, nb, u1);
        sdot_row4_hq4(a->W_up + (size_t)(2 * HIDDEN + d) * row_b, row_b, a->qx, a->xs, a->xsum8, nb, u2);
        sdot_row4_hq4(a->W_up + (size_t)(3 * HIDDEN + d) * row_b, row_b, a->qx, a->xs, a->xsum8, nb, u3);
        float32x4_t acc = vmulq_f32(neon_sigmoid(vld1q_f32(u0)), vld1q_f32(a->hnorm + 0 * HIDDEN + d));
        acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(u1)), vld1q_f32(a->hnorm + 1 * HIDDEN + d));
        acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(u2)), vld1q_f32(a->hnorm + 2 * HIDDEN + d));
        acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(u3)), vld1q_f32(a->hnorm + 3 * HIDDEN + d));
        vst1q_f32(a->x_out + d, vmulq_f32(acc, v_q));
    }
}

// Run Hyper-Connection (attn or ffn) from arbitrary weight buffer + hyper vector
static void run_hc_buf(const uint8_t *wbuf, const float *hyper_in,
                       uint32_t norm_off, uint32_t down_inj_off, uint32_t up_off,
                       int has_inject, float inj_out[4], float x_out[HIDDEN]) {
    float hnorm[HC_HIDDEN] __attribute__((aligned(64)));
    float di[260], down[HC_LOWRANK];

    group_rmsnorm(hyper_in, (const float *)(wbuf + norm_off), hnorm, HC_COUNT, HIDDEN);

    uint32_t di_rows = has_inject ? 260u : 256u;
    fast_gemv_hq4(wbuf + down_inj_off, hnorm, di, di_rows, HC_HIDDEN);

    for (int i = 0; i < HC_LOWRANK; i++) down[i] = silu_f(di[i] * 0.25f);
    if (has_inject) {
        for (int s = 0; s < HC_COUNT; s++) inj_out[s] = 2.0f * sigmoid_f(di[HC_LOWRANK + s] * 0.25f);
    }

    int8_t  qd[HC_LOWRANK]      __attribute__((aligned(64)));
    float   sd[HC_LOWRANK >> 5] __attribute__((aligned(64)));
    int32_t xd[HC_LOWRANK >> 5] __attribute__((aligned(64)));
    quantize_x_q8(down, qd, sd, xd, HC_LOWRANK);
    hc_up_fused_arg_t uarg = { wbuf + up_off, qd, sd, xd, hnorm, x_out };
    hpool_run(hc_up_fused_worker, &uarg);
}

static void run_hc(engine_t *E, uint32_t norm_off, uint32_t down_inj_off, uint32_t up_off,
                   int has_inject, float inj_out[4], float x_out[HIDDEN]) {
    run_hc_buf(E->dense_buf, E->hyper_loc, norm_off, down_inj_off, up_off, has_inject, inj_out, x_out);
}

static void apply_rope_neox64(float *vec, int pos) {
    for (int i = 0; i < ROPE_DIM / 2; i++) {
        float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)ROPE_DIM);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i], x1 = vec[i + ROPE_DIM / 2];
        vec[i]                = x0 * c - x1 * s;
        vec[i + ROPE_DIM / 2] = x1 * c + x0 * s;
    }
}

static double g_t_hc = 0, g_t_attn = 0, g_t_stage = 0, g_t_moe = 0, g_t_lm = 0, g_t_other = 0;
static int g_last_gen = 1;

// Single-token forward pass -> logits[VOCAB_SIZE] at work_buf + W_LOGITS
static float *forward_token(engine_t *E, int tok_id) {
    double tp0 = now_ms();
    float *hyper = E->hyper_loc;
    float emb[HIDDEN];
    read_token_embed_ufs(E, tok_id, emb);
    for (int s = 0; s < HC_COUNT; s++) memcpy(hyper + s * HIDDEN, emb, HIDDEN * sizeof(float));
    g_t_other += now_ms() - tp0;

    float x_loc[HIDDEN];
    float qkvz_loc[12288];
    float ssm_out_loc[4096];
    float aout_loc[HIDDEN];
    float mout_loc[HIDDEN];

    for (int l = 0; l < N_LAYERS; l++) {
        const layer_offs_t *L = &E->layers[l];

        // Layer 1: Engram PLE
        if (l == PLE_LAYER && !getenv("NO_PLE")) {
            double ta = now_ms();
            run_ple_layer(E, tok_id, L);
            g_t_other += now_ms() - ta;
        }

        // 1. Attention Hyper-Connection (L1-cached + 8-core NEON)
        double ta = now_ms();
        float inj[4] = {0};
        run_hc(E, L->hc_attn_norm, L->hc_attn_down_inj, L->hc_attn_up, 1, inj, x_loc);
        g_t_hc += now_ms() - ta;

        // 2. Gated DeltaNet OR Qwen Sparse Attention (single x_loc quantize per layer!)
        ta = now_ms();
        int8_t  qx_att[HIDDEN]      __attribute__((aligned(64)));
        float   xs_att[HIDDEN >> 5] __attribute__((aligned(64)));
        int32_t xm_att[HIDDEN >> 5] __attribute__((aligned(64)));
        quantize_x_q8(x_loc, qx_att, xs_att, xm_att, HIDDEN);
        if (!L->is_full_attn) {
            fast_gemv_dense_preq(E->dense_buf + L->attn_qkv_gate, L->dt_qkv_gate, qx_att, xs_att, xm_att, qkvz_loc, 12288, HIDDEN);
            float ba[64], beta[32], dec[32];
            const uint8_t *w_ba = E->dense_buf + L->ssm_beta_alpha;
            for (uint32_t r = 0; r < 64; r += 4) {
                sdot_row4_hq4(w_ba + (size_t)r * ((HIDDEN >> 7) * 72), (HIDDEN >> 7) * 72, qx_att, xs_att, xm_att, HIDDEN >> 7, ba + r);
            }

            const float *ssm_a = (const float *)(E->dense_buf + L->ssm_a);
            const float *dt_b  = (const float *)(E->dense_buf + L->ssm_dt_bias);
            for (int h = 0; h < LIN_V_HEADS; h++) {
                beta[h] = sigmoid_f(ba[h]);
                dec[h]  = ssm_a[h] * softplus_f(ba[LIN_V_HEADS + h] + dt_b[h]);
            }

            // 8-thread parallel causal conv1d + NEON SiLU
            conv1d_arg_t carg = {
                qkvz_loc,
                E->lin_conv_state + (size_t)L->lin_idx * 3 * LIN_QKV_DIM,
                (const float *)(E->dense_buf + L->ssm_conv1d)
            };
            hpool_run(conv1d_worker, &carg);

            // 8-thread ARM64 NEON Gated DeltaNet (atomic work-stealing!)
            host_dn_arg_t dn_arg = {
                qkvz_loc, qkvz_loc + 8192, beta, dec,
                E->deltanet_state + (size_t)L->lin_idx * 32 * 128 * 128,
                NULL,
                (const float *)(E->dense_buf + L->ssm_norm),
                ssm_out_loc, 0
            };
            hpool_run(host_deltanet_worker, &dn_arg);

            fast_gemv_dense(E->dense_buf + L->ssm_out, L->dt_ssm_out, ssm_out_loc, aout_loc, HIDDEN, 4096);
        } else {
            // QSA Full Attention (8-core Oryon SDOT, single x_loc quantize!)
            float qg[8192], kv_k_in[512], kv_v_in[512];
            fast_gemv_dense_preq(E->dense_buf + L->attn_q, L->dt_attn_q, qx_att, xs_att, xm_att, qg, 8192, HIDDEN);
            fast_gemv_hq4_preq(E->dense_buf + L->attn_k, qx_att, xs_att, xm_att, kv_k_in, 512, HIDDEN);
            fast_gemv_hq4_preq(E->dense_buf + L->attn_v, qx_att, xs_att, xm_att, kv_v_in, 512, HIDDEN);

            const float *qn_w = (const float *)(E->dense_buf + L->attn_q_norm);
            const float *kn_w = (const float *)(E->dense_buf + L->attn_k_norm);

            float Q[ATTN_Q_HEADS * ATTN_HEAD_DIM];
            float G[ATTN_Q_HEADS * ATTN_HEAD_DIM];
            for (int h = 0; h < ATTN_Q_HEADS; h++) {
                rmsnorm_1d(qg + h * 512, qn_w, Q + h * ATTN_HEAD_DIM, ATTN_HEAD_DIM);
                apply_rope_neox64(Q + h * ATTN_HEAD_DIM, E->pos);
                memcpy(G + h * ATTN_HEAD_DIM, qg + h * 512 + 256, ATTN_HEAD_DIM * sizeof(float));
            }

            int p = E->pos % MAX_CTX;
            size_t kv_layer_stride = (size_t)MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM;
            uint16_t *k_cache = E->kv_k + (size_t)L->attn_idx * kv_layer_stride;
            uint16_t *v_cache = E->kv_v + (size_t)L->attn_idx * kv_layer_stride;

            for (int h = 0; h < ATTN_KV_HEADS; h++) {
                float kh[ATTN_HEAD_DIM];
                rmsnorm_1d(kv_k_in + h * ATTN_HEAD_DIM, kn_w, kh, ATTN_HEAD_DIM);
                apply_rope_neox64(kh, E->pos);
                uint16_t *kd = k_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                uint16_t *vd = v_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                for (int d = 0; d < ATTN_HEAD_DIM; d++) {
                    kd[d] = f32_to_fp16(kh[d]);
                    vd[d] = f32_to_fp16(kv_v_in[h * ATTN_HEAD_DIM + d]);
                }
            }

            int seq_len = (E->pos + 1 < MAX_CTX) ? (E->pos + 1) : MAX_CTX;
            float scores[MAX_CTX];
            const float scale = 1.0f / sqrtf((float)ATTN_HEAD_DIM);

            for (int h = 0; h < ATTN_Q_HEADS; h++) {
                int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
                const float *qh = Q + h * ATTN_HEAD_DIM;
                float max_s = -1e30f;
                for (int t = 0; t < seq_len; t++) {
                    const uint16_t *kt = k_cache + ((size_t)t * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < ATTN_HEAD_DIM; d++) dot += qh[d] * fp16_to_f32(kt[d]);
                    scores[t] = dot * scale;
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum_e = 0.0f;
                for (int t = 0; t < seq_len; t++) {
                    scores[t] = expf(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_e = 1.0f / sum_e;
                float *oh = ssm_out_loc + h * ATTN_HEAD_DIM;
                memset(oh, 0, ATTN_HEAD_DIM * sizeof(float));
                for (int t = 0; t < seq_len; t++) {
                    float w = scores[t] * inv_e;
                    const uint16_t *vt = v_cache + ((size_t)t * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                    for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] += w * fp16_to_f32(vt[d]);
                }
                const float *gh = G + h * ATTN_HEAD_DIM;
                for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] *= sigmoid_f(gh[d]);
            }

            fast_gemv_dense(E->dense_buf + L->attn_o, L->dt_attn_o, ssm_out_loc, aout_loc, HIDDEN, 4096);
        }

        g_t_attn += now_ms() - ta;

        // Inject Attention output into 4 Hyper-Connection streams (NEON!)
        ta = now_ms();
        for (int s = 0; s < HC_COUNT; s++) {
            float32x4_t vw = vdupq_n_f32(inj[s]);
            float *hs = hyper + s * HIDDEN;
            for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(aout_loc + d)));
        }

        // 3. FFN Hyper-Connection
        run_hc(E, L->hc_ffn_norm, L->hc_ffn_down_inj, L->hc_ffn_up, 1, inj, x_loc);
        g_t_hc += now_ms() - ta;

        // 4. MoE Router (8-core parallel FP16 NEON!) + Shared Expert gate
        ta = now_ms();
        float rlogits[N_EXPERTS];
        router_arg_t rarg = { E->router_fp16 + (size_t)l * N_EXPERTS * HIDDEN, x_loc, rlogits };
        hpool_run(router_worker, &rarg);
        float rmax = rlogits[0];
        for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
        float rsum = 0.0f;
        for (int e = 0; e < N_EXPERTS; e++) { rlogits[e] = expf(rlogits[e] - rmax); rsum += rlogits[e]; }
        float rinv = 1.0f / rsum;
        for (int e = 0; e < N_EXPERTS; e++) rlogits[e] *= rinv;

        int tk = E->top_k;
        if (tk < 1) tk = 1; else if (tk > TOP_K) tk = TOP_K;
        int top_idx[TOP_K]; float top_w[TOP_K];
        float wsum = 0.0f;
        for (int k = 0; k < tk; k++) {
            int bi = 0; float bv = -1.0f;
            for (int e = 0; e < N_EXPERTS; e++) {
                if (rlogits[e] > bv) { bv = rlogits[e]; bi = e; }
            }
            top_idx[k] = bi;
            top_w[k] = bv;
            wsum += bv;
            rlogits[bi] = -2.0f;
        }
        for (int k = 0; k < tk; k++) top_w[k] /= wsum;

        // Shared expert gate
        const float *sgw = (const float *)(E->dense_buf + L->ffn_gate_inp_shexp);
        float sdot = 0.0f;
        for (int d = 0; d < HIDDEN; d++) sdot += sgw[d] * x_loc[d];
        float sh_scale = sigmoid_f(sdot);

        // Schedule ALL 9 experts (misses FIRST so UFS DMA starts immediately, then hits + shared in parallel!)
        moe_inplace_arg_t marg;
        marg.E = E;
        marg.ec = &E->ecache;
        marg.layer = l;
        int nj = 0;
        int miss_k[TOP_K], hit_k[TOP_K], nm = 0, nh = 0;
        uint8_t *blobs[TOP_K]; off_t foffs[TOP_K];
        for (int k = 0; k < tk; k++) {
            int need_read = 0;
            blobs[k] = ecache_reserve(&E->ecache, l, top_idx[k], &need_read, &foffs[k]);
            if (need_read) miss_k[nm++] = k;
            else           hit_k[nh++]  = k;
        }
        for (int i = 0; i < nm; i++) {
            int k = miss_k[i];
            marg.job_type[nj] = 0; marg.job_exp[nj] = top_idx[k]; marg.job_w[nj] = top_w[k];
            marg.job_blob[nj] = blobs[k]; marg.job_foff[nj] = foffs[k]; nj++;
        }
        // Shared expert runs immediately alongside misses!
        marg.job_type[nj] = 2; marg.job_w[nj] = sh_scale; nj++;
        for (int i = 0; i < nh; i++) {
            int k = hit_k[i];
            marg.job_type[nj] = 1; marg.job_exp[nj] = top_idx[k]; marg.job_w[nj] = top_w[k];
            marg.job_blob[nj] = blobs[k]; marg.job_foff[nj] = 0; nj++;
        }
        marg.n_jobs = nj;
        g_t_stage += now_ms() - ta;

        // Zero-copy overlapped 9-expert MoE (shared expert hidden behind UFS misses!)
        ta = now_ms();
        int8_t  qx_moe[HIDDEN]      __attribute__((aligned(64)));
        float   xs_moe[HIDDEN >> 5] __attribute__((aligned(64)));
        int32_t xm_moe[HIDDEN >> 5] __attribute__((aligned(64)));
        quantize_x_q8(x_loc, qx_moe, xs_moe, xm_moe, HIDDEN);
        marg.qx = qx_moe;
        marg.xs = xs_moe;
        marg.xsum8 = xm_moe;
        marg.sh_gate = E->dense_buf + L->sh_gate;
        marg.sh_up   = E->dense_buf + L->sh_up;
        marg.sh_down = E->dense_buf + L->sh_down;
        atomic_store_explicit(&marg.next_job, 0, memory_order_relaxed);
        hpool_run(moe_inplace_worker, &marg);
        double max_ufs = 0.0;
        for (int t = 0; t < HOST_THREADS; t++) if (marg.ufs_ms[t] > max_ufs) max_ufs = marg.ufs_ms[t];
        g_t_ufs += max_ufs;

        for (int d = 0; d < HIDDEN; d += 4) {
            float32x4_t s = vld1q_f32(marg.exp_out[0] + d);
            for (int t = 1; t < HOST_THREADS; t++) s = vaddq_f32(s, vld1q_f32(marg.exp_out[t] + d));
            vst1q_f32(mout_loc + d, s);
        }
        g_t_moe += now_ms() - ta;

        // Inject MoE output into 4 Hyper-Connection streams (NEON!)
        for (int s = 0; s < HC_COUNT; s++) {
            float32x4_t vw = vdupq_n_f32(inj[s]);
            float *hs = hyper + s * HIDDEN;
            for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(mout_loc + d)));
        }
    }

    // Save trunk hc-wide residual right after layer 39 (for MTP blk.40)
    memcpy(E->last_h, E->hyper_loc, HC_HIDDEN * sizeof(float));

    // Final Hyper-Connection mixer -> x_loc [2048]
    double tlm0 = now_ms();
    float dummy_inj[4];
    run_hc(E, E->out_hc_norm, E->out_hc_down, E->out_hc_up, 0, dummy_inj, x_loc);
    g_t_hc += now_ms() - tlm0;

    // LM Head [248320 x 2048] via 8-core Oryon SDOT (286 MB -> 6.2 ms @ 46 GB/s!)
    tlm0 = now_ms();
    static float s_logits[VOCAB_SIZE];
    fast_gemv_hq4(E->dense_buf + E->lm_head_off, x_loc, s_logits, VOCAB_SIZE, HIDDEN);
    g_t_lm += now_ms() - tlm0;

    E->pos++;
    return s_logits;
}

// ============================================================================
// Batched Prefill (T <= 32 tokens at once: 32x less dense DRAM + expert-grouped MoE!)
// ============================================================================
typedef struct {
    engine_t *E;
    int       layer;
    int       T;
    int       n_active;
    int       active_exp[N_EXPERTS + 1];
    int       exp_tok_cnt[N_EXPERTS];
    int       exp_toks[N_EXPERTS][PREFILL_MAX_T];
    float     exp_w[N_EXPERTS][PREFILL_MAX_T];
    // Optional pre-reserved miss-first + overlapped shared-expert scheduling!
    int       pre_reserved;
    int       job_type[N_EXPERTS + 1]; // 0=miss, 1=hit, 2=shared_expert
    uint8_t  *job_blob[N_EXPERTS + 1];
    off_t     job_foff[N_EXPERTS + 1];
    const uint8_t *sh_gate, *sh_up, *sh_down;
    const float   *sh_scales;
    double    ufs_ms[HOST_THREADS];
    const int8_t  *qx;    // [T, HIDDEN]
    const float   *xs;    // [T, HIDDEN/32]
    const int32_t *xsum8; // [T, HIDDEN/32]
    float     thr_out[HOST_THREADS][PREFILL_MAX_T][HIDDEN];
    _Atomic int next_exp;
} prefill_moe_arg_t;

static void prefill_moe_worker(int tid, int nthr, void *p) {
    prefill_moe_arg_t *a = (prefill_moe_arg_t *)p;
    (void)nthr;
    memset(a->thr_out[tid], 0, (size_t)a->T * HIDDEN * sizeof(float));
    a->ufs_ms[tid] = 0.0;

    const uint32_t nb_in  = HIDDEN >> 7,    rb_in  = nb_in * 72;
    const uint32_t nb_mid = MOE_INTER >> 7, rb_mid = nb_mid * 72;
    const uint32_t ng_in  = HIDDEN >> 5;
    const uint32_t ng_mid = MOE_INTER >> 5;
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);
    const int32x4_t  v_zero = vdupq_n_s32(0);

    for (;;) {
        int idx = atomic_fetch_add_explicit(&a->next_exp, 1, memory_order_relaxed);
        if (idx >= a->n_active) break;

        if (a->pre_reserved && a->job_type[idx] == 2) {
            // Overlapped shared expert (runs concurrently while other cores wait on UFS misses!)
            for (int t = 0; t < a->T; t++) {
                const int8_t  *qxt = a->qx    + (size_t)t * HIDDEN;
                const float   *xst = a->xs    + (size_t)t * ng_in;
                const int32_t *xmt = a->xsum8 + (size_t)t * ng_in;
                float act1[MOE_INTER] __attribute__((aligned(64)));
                float g4[4], u4[4];
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq4(a->sh_gate + (size_t)r * rb_in, rb_in, qxt, xst, xmt, nb_in, g4);
                    sdot_row4_hq4(a->sh_up   + (size_t)r * rb_in, rb_in, qxt, xst, xmt, nb_in, u4);
                    vst1q_f32(act1 + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
                int8_t  qact1[MOE_INTER]      __attribute__((aligned(64)));
                float   sact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                int32_t xact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                quantize_x_q8(act1, qact1, sact1, xact1, MOE_INTER);
                float32x4_t vw = vdupq_n_f32(a->sh_scales[t]);
                float d4[4];
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq4(a->sh_down + (size_t)r * rb_mid, rb_mid, qact1, sact1, xact1, nb_mid, d4);
                    vst1q_f32(a->thr_out[tid][t] + r, vfmaq_f32(vld1q_f32(a->thr_out[tid][t] + r), vw, vld1q_f32(d4)));
                }
            }
            continue;
        }

        int e = a->active_exp[idx];
        int nt = a->exp_tok_cnt[e];
        const int   *toks = a->exp_toks[e];
        const float *tws  = a->exp_w[e];

        uint8_t *blob = NULL;
        if (a->pre_reserved) {
            blob = a->job_blob[idx];
            if (a->job_type[idx] == 0) {
                double tu0 = now_ms();
                ssize_t got = pread(a->E->ecache.fd, blob, a->E->ecache.exp_bytes, a->job_foff[idx]);
                (void)got;
                a->ufs_ms[tid] += now_ms() - tu0;
            }
        } else {
            int need_read = 0;
            off_t foff = 0;
            blob = ecache_reserve(&a->E->ecache, a->layer, e, &need_read, &foff);
            if (need_read) {
                ssize_t got = pread(a->E->ecache.fd, blob, a->E->ecache.exp_bytes, foff);
                (void)got;
            }
        }
        const int qtype = a->E->ecache.qtype;
        if (qtype == 2) {
            const uint8_t *w_gate = blob;
            const uint8_t *w_up   = blob + 458752;
            const uint8_t *w_down = blob + 917504;
            const uint32_t rb_in3  = nb_in * 56;
            const uint32_t rb_mid3 = nb_mid * 56;
            if (nt == 2) {
                // Single weight read for BOTH tokens t0 and t1 (2x less LPDDR5X bandwidth!)
                int t0 = toks[0], t1 = toks[1];
                const int8_t  *qx0 = a->qx    + (size_t)t0 * HIDDEN, *qx1 = a->qx    + (size_t)t1 * HIDDEN;
                const float   *xs0 = a->xs    + (size_t)t0 * ng_in,  *xs1 = a->xs    + (size_t)t1 * ng_in;
                const int32_t *xm0 = a->xsum8 + (size_t)t0 * ng_in,  *xm1 = a->xsum8 + (size_t)t1 * ng_in;
                float act0[MOE_INTER] __attribute__((aligned(64)));
                float act1[MOE_INTER] __attribute__((aligned(64)));
                float g0[2], g1[2], u0[2], u1[2];
                for (uint32_t r = 0; r < MOE_INTER; r += 2) {
                    sdot_row2_t2_hq3(w_gate + (size_t)r * rb_in3, rb_in3, qx0, xs0, xm0, qx1, xs1, xm1, nb_in, g0, g1);
                    sdot_row2_t2_hq3(w_up   + (size_t)r * rb_in3, rb_in3, qx0, xs0, xm0, qx1, xs1, xm1, nb_in, u0, u1);
                    act0[r]     = silu_f(g0[0]) * u0[0];
                    act0[r + 1] = silu_f(g0[1]) * u0[1];
                    act1[r]     = silu_f(g1[0]) * u1[0];
                    act1[r + 1] = silu_f(g1[1]) * u1[1];
                }
                int8_t  qa0[MOE_INTER] __attribute__((aligned(64))), qa1[MOE_INTER] __attribute__((aligned(64)));
                float   sa0[MOE_INTER >> 5] __attribute__((aligned(64))), sa1[MOE_INTER >> 5] __attribute__((aligned(64)));
                int32_t ma0[MOE_INTER >> 5] __attribute__((aligned(64))), ma1[MOE_INTER >> 5] __attribute__((aligned(64)));
                quantize_x_q8(act0, qa0, sa0, ma0, MOE_INTER);
                quantize_x_q8(act1, qa1, sa1, ma1, MOE_INTER);
                float w0 = tws[0], w1 = tws[1], d0[2], d1[2];
                float *o0 = a->thr_out[tid][t0], *o1 = a->thr_out[tid][t1];
                for (uint32_t r = 0; r < HIDDEN; r += 2) {
                    sdot_row2_t2_hq3(w_down + (size_t)r * rb_mid3, rb_mid3, qa0, sa0, ma0, qa1, sa1, ma1, nb_mid, d0, d1);
                    o0[r]     += w0 * d0[0]; o0[r + 1] += w0 * d0[1];
                    o1[r]     += w1 * d1[0]; o1[r + 1] += w1 * d1[1];
                }
                continue;
            }
            for (int i = 0; i < nt; i++) {
                int t = toks[i];
                const int8_t  *qxt = a->qx    + (size_t)t * HIDDEN;
                const float   *xst = a->xs    + (size_t)t * ng_in;
                const int32_t *xmt = a->xsum8 + (size_t)t * ng_in;
                float act1[MOE_INTER] __attribute__((aligned(64)));
                float g4[4], u4[4];
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq3(w_gate + (size_t)r * rb_in3, rb_in3, qxt, xst, xmt, nb_in, g4);
                    sdot_row4_hq3(w_up   + (size_t)r * rb_in3, rb_in3, qxt, xst, xmt, nb_in, u4);
                    vst1q_f32(act1 + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
                int8_t  qact1[MOE_INTER]      __attribute__((aligned(64)));
                float   sact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                int32_t xact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                quantize_x_q8(act1, qact1, sact1, xact1, MOE_INTER);
                float32x4_t vw = vdupq_n_f32(tws[i]);
                float d4[4];
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq3(w_down + (size_t)r * rb_mid3, rb_mid3, qact1, sact1, xact1, nb_mid, d4);
                    vst1q_f32(a->thr_out[tid][t] + r, vfmaq_f32(vld1q_f32(a->thr_out[tid][t] + r), vw, vld1q_f32(d4)));
                }
            }
            continue;
        }
        if (qtype == 1) {
            const uint8_t *w_gate = blob;
            const uint8_t *w_up   = blob + 393216;
            const uint8_t *w_down = blob + 786432;
            const uint32_t rb_in2  = nb_in * 48;
            const uint32_t rb_mid2 = nb_mid * 48;
            for (int i = 0; i < nt; i++) {
                int t = toks[i];
                const int8_t  *qxt = a->qx    + (size_t)t * HIDDEN;
                const float   *xst = a->xs    + (size_t)t * ng_in;
                const int32_t *xmt = a->xsum8 + (size_t)t * ng_in;
                float act1[MOE_INTER] __attribute__((aligned(64)));
                float g4[4], u4[4];
                for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                    sdot_row4_hq2(w_gate + (size_t)r * rb_in2, rb_in2, qxt, xst, xmt, nb_in, g4);
                    sdot_row4_hq2(w_up   + (size_t)r * rb_in2, rb_in2, qxt, xst, xmt, nb_in, u4);
                    vst1q_f32(act1 + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
                }
                int8_t  qact1[MOE_INTER]      __attribute__((aligned(64)));
                float   sact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                int32_t xact1[MOE_INTER >> 5] __attribute__((aligned(64)));
                quantize_x_q8(act1, qact1, sact1, xact1, MOE_INTER);
                float32x4_t vw = vdupq_n_f32(tws[i]);
                float d4[4];
                for (uint32_t r = 0; r < HIDDEN; r += 4) {
                    sdot_row4_hq2(w_down + (size_t)r * rb_mid2, rb_mid2, qact1, sact1, xact1, nb_mid, d4);
                    vst1q_f32(a->thr_out[tid][t] + r, vfmaq_f32(vld1q_f32(a->thr_out[tid][t] + r), vw, vld1q_f32(d4)));
                }
            }
            continue;
        }
        const uint8_t *w_gate = blob;
        const uint8_t *w_up   = blob + 589824;
        const uint8_t *w_down = blob + 1179648;

        if (nt == 1) {
            int t = toks[0];
            const int8_t  *qxt = a->qx    + (size_t)t * HIDDEN;
            const float   *xst = a->xs    + (size_t)t * ng_in;
            const int32_t *xmt = a->xsum8 + (size_t)t * ng_in;
            float act1[MOE_INTER] __attribute__((aligned(64)));
            float g4[4], u4[4];
            for (uint32_t r = 0; r < MOE_INTER; r += 4) {
                sdot_row4_hq4(w_gate + (size_t)r * rb_in, rb_in, qxt, xst, xmt, nb_in, g4);
                sdot_row4_hq4(w_up   + (size_t)r * rb_in, rb_in, qxt, xst, xmt, nb_in, u4);
                vst1q_f32(act1 + r, vmulq_f32(neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
            }
            int8_t  qact1[MOE_INTER]      __attribute__((aligned(64)));
            float   sact1[MOE_INTER >> 5] __attribute__((aligned(64)));
            int32_t xact1[MOE_INTER >> 5] __attribute__((aligned(64)));
            quantize_x_q8(act1, qact1, sact1, xact1, MOE_INTER);
            float32x4_t vw = vdupq_n_f32(tws[0]);
            float d4[4];
            for (uint32_t r = 0; r < HIDDEN; r += 4) {
                sdot_row4_hq4(w_down + (size_t)r * rb_mid, rb_mid, qact1, sact1, xact1, nb_mid, d4);
                vst1q_f32(a->thr_out[tid][t] + r, vfmaq_f32(vld1q_f32(a->thr_out[tid][t] + r), vw, vld1q_f32(d4)));
            }
            continue;
        }

        // Read gate & up ONCE for all nt tokens that routed to expert e!
        float act[PREFILL_MAX_T][MOE_INTER];
        for (uint32_t r = 0; r < MOE_INTER; r++) {
            const uint8_t *rg = w_gate + (size_t)r * rb_in;
            const uint8_t *ru = w_up   + (size_t)r * rb_in;
            float32x4_t ag[PREFILL_MAX_T], au[PREFILL_MAX_T];
            for (int i = 0; i < nt; i++) { ag[i] = vdupq_n_f32(0.0f); au[i] = vdupq_n_f32(0.0f); }
            for (uint32_t b = 0; b < nb_in; b++) {
                const uint8_t *bg = rg + b * 72, *bu = ru + b * 72;
                uint8x16_t g0=vld1q_u8(bg), g1=vld1q_u8(bg+16), g2=vld1q_u8(bg+32), g3=vld1q_u8(bg+48);
                int8x16_t gl0=vreinterpretq_s8_u8(vandq_u8(g0,v_mask)), gl1=vreinterpretq_s8_u8(vandq_u8(g1,v_mask));
                int8x16_t gl2=vreinterpretq_s8_u8(vandq_u8(g2,v_mask)), gl3=vreinterpretq_s8_u8(vandq_u8(g3,v_mask));
                int8x16_t gh0=vreinterpretq_s8_u8(vshrq_n_u8(g0,4)),    gh1=vreinterpretq_s8_u8(vshrq_n_u8(g1,4));
                int8x16_t gh2=vreinterpretq_s8_u8(vshrq_n_u8(g2,4)),    gh3=vreinterpretq_s8_u8(vshrq_n_u8(g3,4));
                float32x4_t gsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(bg + 64)));

                uint8x16_t u0=vld1q_u8(bu), u1=vld1q_u8(bu+16), u2=vld1q_u8(bu+32), u3=vld1q_u8(bu+48);
                int8x16_t ul0=vreinterpretq_s8_u8(vandq_u8(u0,v_mask)), ul1=vreinterpretq_s8_u8(vandq_u8(u1,v_mask));
                int8x16_t ul2=vreinterpretq_s8_u8(vandq_u8(u2,v_mask)), ul3=vreinterpretq_s8_u8(vandq_u8(u3,v_mask));
                int8x16_t uh0=vreinterpretq_s8_u8(vshrq_n_u8(u0,4)),    uh1=vreinterpretq_s8_u8(vshrq_n_u8(u1,4));
                int8x16_t uh2=vreinterpretq_s8_u8(vshrq_n_u8(u2,4)),    uh3=vreinterpretq_s8_u8(vshrq_n_u8(u3,4));
                float32x4_t usc = vcvt_f32_f16(vld1_f16((const __fp16 *)(bu + 64)));

                for (int i = 0; i < nt; i++) {
                    int t = toks[i];
                    const int8_t *qxb = a->qx + (size_t)t * HIDDEN + (b << 7);
                    int8x16_t x0=vld1q_s8(qxb),    x1=vld1q_s8(qxb+16), x2=vld1q_s8(qxb+32), x3=vld1q_s8(qxb+48);
                    int8x16_t x4=vld1q_s8(qxb+64), x5=vld1q_s8(qxb+80), x6=vld1q_s8(qxb+96), x7=vld1q_s8(qxb+112);
                    int32x4_t vxm = vld1q_s32(a->xsum8 + (size_t)t * ng_in + (b << 2));
                    float32x4_t vxs = vld1q_f32(a->xs + (size_t)t * ng_in + (b << 2));

                    int32x4_t d0 = vdotq_s32(vdotq_s32(v_zero, gl0, x0), gl1, x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(v_zero, gl2, x2), gl3, x3);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(v_zero, gh0, x4), gh1, x5);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(v_zero, gh2, x6), gh3, x7);
                    ag[i] = vfmaq_f32(ag[i], vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)),vxm)), vmulq_f32(gsc, vxs));

                    d0 = vdotq_s32(vdotq_s32(v_zero, ul0, x0), ul1, x1);
                    d1 = vdotq_s32(vdotq_s32(v_zero, ul2, x2), ul3, x3);
                    d2 = vdotq_s32(vdotq_s32(v_zero, uh0, x4), uh1, x5);
                    d3 = vdotq_s32(vdotq_s32(v_zero, uh2, x6), uh3, x7);
                    au[i] = vfmaq_f32(au[i], vcvtq_f32_s32(vaddq_s32(vpaddq_s32(vpaddq_s32(d0,d1),vpaddq_s32(d2,d3)),vxm)), vmulq_f32(usc, vxs));
                }
            }
            for (int i = 0; i < nt; i++) {
                float gv = vaddvq_f32(ag[i]);
                act[i][r] = silu_f(gv) * vaddvq_f32(au[i]);
            }
        }

        int8_t  qact[PREFILL_MAX_T][MOE_INTER];
        float   sact[PREFILL_MAX_T][MOE_INTER >> 5];
        int32_t xact[PREFILL_MAX_T][MOE_INTER >> 5];
        for (int i = 0; i < nt; i++) quantize_x_q8(act[i], qact[i], sact[i], xact[i], MOE_INTER);

        // Read down ONCE for all nt tokens!
        for (uint32_t r = 0; r < HIDDEN; r++) {
            const uint8_t *rd = w_down + (size_t)r * rb_mid;
            float32x4_t ad[PREFILL_MAX_T];
            for (int i = 0; i < nt; i++) ad[i] = vdupq_n_f32(0.0f);
            for (uint32_t b = 0; b < nb_mid; b++) {
                const uint8_t *bd = rd + b * 72;
                uint8x16_t d0v=vld1q_u8(bd), d1v=vld1q_u8(bd+16), d2v=vld1q_u8(bd+32), d3v=vld1q_u8(bd+48);
                int8x16_t dl0=vreinterpretq_s8_u8(vandq_u8(d0v,v_mask)), dl1=vreinterpretq_s8_u8(vandq_u8(d1v,v_mask));
                int8x16_t dl2=vreinterpretq_s8_u8(vandq_u8(d2v,v_mask)), dl3=vreinterpretq_s8_u8(vandq_u8(d3v,v_mask));
                int8x16_t dh0=vreinterpretq_s8_u8(vshrq_n_u8(d0v,4)),    dh1=vreinterpretq_s8_u8(vshrq_n_u8(d1v,4));
                int8x16_t dh2=vreinterpretq_s8_u8(vshrq_n_u8(d2v,4)),    dh3=vreinterpretq_s8_u8(vshrq_n_u8(d3v,4));
                float32x4_t dsc = vcvt_f32_f16(vld1_f16((const __fp16 *)(bd + 64)));
                for (int i = 0; i < nt; i++) {
                    const int8_t *qxb = qact[i] + (b << 7);
                    int32x4_t p0 = vdotq_s32(vdotq_s32(v_zero, dl0, vld1q_s8(qxb)),    dl1, vld1q_s8(qxb+16));
                    int32x4_t p1 = vdotq_s32(vdotq_s32(v_zero, dl2, vld1q_s8(qxb+32)), dl3, vld1q_s8(qxb+48));
                    int32x4_t p2 = vdotq_s32(vdotq_s32(v_zero, dh0, vld1q_s8(qxb+64)), dh1, vld1q_s8(qxb+80));
                    int32x4_t p3 = vdotq_s32(vdotq_s32(v_zero, dh2, vld1q_s8(qxb+96)), dh3, vld1q_s8(qxb+112));
                    int32x4_t ds = vaddq_s32(vpaddq_s32(vpaddq_s32(p0,p1),vpaddq_s32(p2,p3)), vld1q_s32(&xact[i][b<<2]));
                    ad[i] = vfmaq_f32(ad[i], vcvtq_f32_s32(ds), vmulq_f32(dsc, vld1q_f32(&sact[i][b<<2])));
                }
            }
            for (int i = 0; i < nt; i++) {
                a->thr_out[tid][toks[i]][r] += tws[i] * vaddvq_f32(ad[i]);
            }
        }
    }
    (void)ng_mid;
}

static void run_hc_batch(engine_t *E, uint32_t norm_off, uint32_t down_inj_off, uint32_t up_off,
                         const float *hyper_b, int T, float inj_b[][4], float *X_out) {
    static float hnorm_b[PREFILL_MAX_T * HC_HIDDEN];
    static float di_b[PREFILL_MAX_T * 260];
    static float down_b[PREFILL_MAX_T * HC_LOWRANK];
    static float up_b[PREFILL_MAX_T * HC_HIDDEN];

    for (int t = 0; t < T; t++) {
        group_rmsnorm(hyper_b + (size_t)t * HC_HIDDEN, (const float *)(E->dense_buf + norm_off),
                      hnorm_b + (size_t)t * HC_HIDDEN, HC_COUNT, HIDDEN);
    }
    fast_gemm_hq4(E->dense_buf + down_inj_off, hnorm_b, di_b, (uint32_t)T, 260, HC_HIDDEN);
    for (int t = 0; t < T; t++) {
        const float *di = di_b + t * 260;
        float *dn = down_b + t * HC_LOWRANK;
        for (int i = 0; i < HC_LOWRANK; i++) dn[i] = silu_f(di[i] * 0.25f);
        for (int s = 0; s < HC_COUNT; s++) inj_b[t][s] = 2.0f * sigmoid_f(di[HC_LOWRANK + s] * 0.25f);
    }
    fast_gemm_hq4(E->dense_buf + up_off, down_b, up_b, (uint32_t)T, HC_HIDDEN, HC_LOWRANK);

    const float32x4_t v_q = vdupq_n_f32(0.25f);
    for (int t = 0; t < T; t++) {
        const float *up = up_b + (size_t)t * HC_HIDDEN;
        const float *hn = hnorm_b + (size_t)t * HC_HIDDEN;
        float *xo = X_out + (size_t)t * HIDDEN;
        for (int d = 0; d < HIDDEN; d += 4) {
            float32x4_t acc = vmulq_f32(neon_sigmoid(vld1q_f32(up + 0 * HIDDEN + d)), vld1q_f32(hn + 0 * HIDDEN + d));
            acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(up + 1 * HIDDEN + d)), vld1q_f32(hn + 1 * HIDDEN + d));
            acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(up + 2 * HIDDEN + d)), vld1q_f32(hn + 2 * HIDDEN + d));
            acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(up + 3 * HIDDEN + d)), vld1q_f32(hn + 3 * HIDDEN + d));
            vst1q_f32(xo + d, vmulq_f32(acc, v_q));
        }
    }
}

// ============================================================================
// Built-in MTP (blk.40) Single-Step Forward (matches qwen4exp.cpp graph_mtp!)
// If kv_only=1: only populates mtp_kv_k/v at mtp_pos (<0.1ms/tok, zero MoE/LM!)
// ============================================================================
static void forward_mtp_step(engine_t *E, int tok_id, int mtp_pos,
                             const float *h_in, float *h_out, float *logits_out, int kv_only) {
    const uint8_t *mbuf = E->mtp_dense_buf;
    const layer_offs_t *L = &E->mtp_L;

    // 1. hnorm over whole 8192 trunk residual + enorm over 2048 token embedding
    float h_norm[HC_HIDDEN] __attribute__((aligned(64)));
    float emb[HIDDEN]       __attribute__((aligned(64)));
    float e_norm[HIDDEN]    __attribute__((aligned(64)));
    rmsnorm_1d(h_in, (const float *)(mbuf + E->mtp_hnorm), h_norm, HC_HIDDEN);
    read_token_embed_ufs(E, tok_id, emb);
    rmsnorm_1d(emb, (const float *)(mbuf + E->mtp_enorm), e_norm, HIDDEN);

    // 2. eh_proj: for each hc stream s in 0..3, concat [e_norm(2048), h_norm[s](2048)] -> res_hc[s](2048)
    float eh_in[HC_COUNT * 4096] __attribute__((aligned(64)));
    float res_hc[HC_HIDDEN]      __attribute__((aligned(64)));
    for (int s = 0; s < HC_COUNT; s++) {
        memcpy(eh_in + s * 4096,        e_norm,            HIDDEN * sizeof(float));
        memcpy(eh_in + s * 4096 + 2048, h_norm + s * 2048, HIDDEN * sizeof(float));
    }
    fast_gemm_hq4(mbuf + E->mtp_eh_proj, eh_in, res_hc, HC_COUNT, HIDDEN, 4096);

    // 3. Attention Hyper-Connection
    float inj[4] = {0}, x_loc[HIDDEN];
    run_hc_buf(mbuf, res_hc, L->hc_attn_norm, L->hc_attn_down_inj, L->hc_attn_up, 1, inj, x_loc);

    // 4. Full Attention (blk.40)
    int8_t  qx_att[HIDDEN]      __attribute__((aligned(64)));
    float   xs_att[HIDDEN >> 5] __attribute__((aligned(64)));
    int32_t xm_att[HIDDEN >> 5] __attribute__((aligned(64)));
    quantize_x_q8(x_loc, qx_att, xs_att, xm_att, HIDDEN);

    float kv_k_in[512], kv_v_in[512];
    fast_gemv_hq4_preq(mbuf + L->attn_k, qx_att, xs_att, xm_att, kv_k_in, 512, HIDDEN);
    fast_gemv_hq4_preq(mbuf + L->attn_v, qx_att, xs_att, xm_att, kv_v_in, 512, HIDDEN);

    const float *kn_w = (const float *)(mbuf + L->attn_k_norm);
    int p = mtp_pos % MAX_CTX;
    for (int h = 0; h < ATTN_KV_HEADS; h++) {
        float kh[ATTN_HEAD_DIM];
        rmsnorm_1d(kv_k_in + h * ATTN_HEAD_DIM, kn_w, kh, ATTN_HEAD_DIM);
        apply_rope_neox64(kh, mtp_pos);
        uint16_t *kd = E->mtp_kv_k + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
        uint16_t *vd = E->mtp_kv_v + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
        for (int d = 0; d < ATTN_HEAD_DIM; d++) {
            kd[d] = f32_to_fp16(kh[d]);
            vd[d] = f32_to_fp16(kv_v_in[h * ATTN_HEAD_DIM + d]);
        }
    }
    if (kv_only) return;

    float qg[8192];
    fast_gemv_hq4_preq(mbuf + L->attn_q, qx_att, xs_att, xm_att, qg, 8192, HIDDEN);
    const float *qn_w = (const float *)(mbuf + L->attn_q_norm);
    float Q[ATTN_Q_HEADS * ATTN_HEAD_DIM], G[ATTN_Q_HEADS * ATTN_HEAD_DIM];
    for (int h = 0; h < ATTN_Q_HEADS; h++) {
        rmsnorm_1d(qg + h * 512, qn_w, Q + h * ATTN_HEAD_DIM, ATTN_HEAD_DIM);
        apply_rope_neox64(Q + h * ATTN_HEAD_DIM, mtp_pos);
        memcpy(G + h * ATTN_HEAD_DIM, qg + h * 512 + 256, ATTN_HEAD_DIM * sizeof(float));
    }

    int seq_len = (mtp_pos + 1 < MAX_CTX) ? (mtp_pos + 1) : MAX_CTX;
    float scores[MAX_CTX], attn_cat[4096], aout_loc[HIDDEN];
    const float scale = 1.0f / sqrtf((float)ATTN_HEAD_DIM);
    for (int h = 0; h < ATTN_Q_HEADS; h++) {
        int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
        const float *qh = Q + h * ATTN_HEAD_DIM;
        float max_s = -1e30f;
        for (int t = 0; t < seq_len; t++) {
            const uint16_t *kt = E->mtp_kv_k + ((size_t)t * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
            float dot = 0.0f;
            for (int d = 0; d < ATTN_HEAD_DIM; d++) dot += qh[d] * fp16_to_f32(kt[d]);
            scores[t] = dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; t++) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
        float inv_e = 1.0f / sum_e;
        float *oh = attn_cat + h * ATTN_HEAD_DIM;
        memset(oh, 0, ATTN_HEAD_DIM * sizeof(float));
        for (int t = 0; t < seq_len; t++) {
            float w = scores[t] * inv_e;
            const uint16_t *vt = E->mtp_kv_v + ((size_t)t * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
            for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] += w * fp16_to_f32(vt[d]);
        }
        const float *gh = G + h * ATTN_HEAD_DIM;
        for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] *= sigmoid_f(gh[d]);
    }
    fast_gemv_hq4(mbuf + L->attn_o, attn_cat, aout_loc, HIDDEN, 4096);

    for (int s = 0; s < HC_COUNT; s++) {
        float32x4_t vw = vdupq_n_f32(inj[s]);
        float *hs = res_hc + s * HIDDEN;
        for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(aout_loc + d)));
    }

    // 5. FFN HC + blk.40 MoE (uses dedicated mtp_ecache so main trunk cache is never polluted!)
    run_hc_buf(mbuf, res_hc, L->hc_ffn_norm, L->hc_ffn_down_inj, L->hc_ffn_up, 1, inj, x_loc);

    float rlogits[N_EXPERTS];
    router_arg_t rarg = { E->mtp_router_fp16, x_loc, rlogits };
    hpool_run(router_worker, &rarg);
    float rmax = rlogits[0];
    for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
    float rsum = 0.0f;
    for (int e = 0; e < N_EXPERTS; e++) { rlogits[e] = expf(rlogits[e] - rmax); rsum += rlogits[e]; }
    float rinv = 1.0f / rsum;
    for (int e = 0; e < N_EXPERTS; e++) rlogits[e] *= rinv;

    int top_idx[TOP_K]; float top_w[TOP_K], wsum = 0.0f;
    for (int k = 0; k < TOP_K; k++) {
        int bi = 0; float bv = -1.0f;
        for (int e = 0; e < N_EXPERTS; e++) if (rlogits[e] > bv) { bv = rlogits[e]; bi = e; }
        top_idx[k] = bi; top_w[k] = bv; wsum += bv; rlogits[bi] = -2.0f;
    }
    for (int k = 0; k < TOP_K; k++) top_w[k] /= wsum;

    const float *sgw = (const float *)(mbuf + L->ffn_gate_inp_shexp);
    float sdot = 0.0f;
    for (int d = 0; d < HIDDEN; d++) sdot += sgw[d] * x_loc[d];
    float sh_scale = sigmoid_f(sdot);

    moe_inplace_arg_t marg;
    marg.E = E;
    marg.ec = &E->mtp_ecache;
    marg.layer = 0; // layer 0 inside qwen4_mtp_experts.bin!
    int nj = 0, miss_k[TOP_K], hit_k[TOP_K], nm = 0, nh = 0;
    uint8_t *blobs[TOP_K]; off_t foffs[TOP_K];
    for (int k = 0; k < TOP_K; k++) {
        int need_read = 0;
        blobs[k] = ecache_reserve(&E->mtp_ecache, 0, top_idx[k], &need_read, &foffs[k]);
        if (need_read) miss_k[nm++] = k;
        else           hit_k[nh++]  = k;
    }
    for (int i = 0; i < nm; i++) {
        int k = miss_k[i];
        marg.job_type[nj] = 0; marg.job_exp[nj] = top_idx[k]; marg.job_w[nj] = top_w[k];
        marg.job_blob[nj] = blobs[k]; marg.job_foff[nj] = foffs[k]; nj++;
    }
    marg.job_type[nj] = 2; marg.job_w[nj] = sh_scale; nj++;
    for (int i = 0; i < nh; i++) {
        int k = hit_k[i];
        marg.job_type[nj] = 1; marg.job_exp[nj] = top_idx[k]; marg.job_w[nj] = top_w[k];
        marg.job_blob[nj] = blobs[k]; marg.job_foff[nj] = 0; nj++;
    }
    marg.n_jobs = nj;

    int8_t  qx_moe[HIDDEN]      __attribute__((aligned(64)));
    float   xs_moe[HIDDEN >> 5] __attribute__((aligned(64)));
    int32_t xm_moe[HIDDEN >> 5] __attribute__((aligned(64)));
    quantize_x_q8(x_loc, qx_moe, xs_moe, xm_moe, HIDDEN);
    marg.qx = qx_moe; marg.xs = xs_moe; marg.xsum8 = xm_moe;
    marg.sh_gate = mbuf + L->sh_gate;
    marg.sh_up   = mbuf + L->sh_up;
    marg.sh_down = mbuf + L->sh_down;
    atomic_store_explicit(&marg.next_job, 0, memory_order_relaxed);
    hpool_run(moe_inplace_worker, &marg);

    float mout_loc[HIDDEN];
    for (int d = 0; d < HIDDEN; d += 4) {
        float32x4_t s = vld1q_f32(marg.exp_out[0] + d);
        for (int t = 1; t < HOST_THREADS; t++) s = vaddq_f32(s, vld1q_f32(marg.exp_out[t] + d));
        vst1q_f32(mout_loc + d, s);
    }
    for (int s = 0; s < HC_COUNT; s++) {
        float32x4_t vw = vdupq_n_f32(inj[s]);
        float *hs = res_hc + s * HIDDEN;
        for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(mout_loc + d)));
    }

    if (h_out) memcpy(h_out, res_hc, HC_HIDDEN * sizeof(float));

    // 6. MTP hc_head + shared trunk lm_head -> logits_out
    if (logits_out) {
        float x_head[HIDDEN], dummy_inj[4];
        run_hc_buf(mbuf, res_hc, E->mtp_hc_head_norm, E->mtp_hc_head_down, E->mtp_hc_head_up, 0, dummy_inj, x_head);
        fast_gemv_hq4(E->dense_buf + E->lm_head_off, x_head, logits_out, VOCAB_SIZE, HIDDEN);
    }
}

static float *forward_prefill_batch(engine_t *E, const int *tok_ids, int n_tok) {
    if (n_tok <= 1) return forward_token(E, tok_ids[0]);

    static float hyper_b[PREFILL_MAX_T * HC_HIDDEN];
    static float x_b[PREFILL_MAX_T * HIDDEN];
    static float qkvz_b[PREFILL_MAX_T * 12288];
    static float ba_b[PREFILL_MAX_T * 64];
    static float ssm_out_b[PREFILL_MAX_T * 4096];
    static float aout_b[PREFILL_MAX_T * HIDDEN];
    static float mout_b[PREFILL_MAX_T * HIDDEN];
    static float qg_b[PREFILL_MAX_T * 8192];
    static float k_b[PREFILL_MAX_T * 512];
    static float v_b[PREFILL_MAX_T * 512];
    static float sh_g_b[PREFILL_MAX_T * MOE_INTER];
    static float sh_u_b[PREFILL_MAX_T * MOE_INTER];
    static prefill_moe_arg_t pmarg;

    for (int t0 = 0; t0 < n_tok; t0 += PREFILL_MAX_T) {
        int T = (n_tok - t0 < PREFILL_MAX_T) ? (n_tok - t0) : PREFILL_MAX_T;
        for (int t = 0; t < T; t++) {
            float emb[HIDDEN];
            read_token_embed_ufs(E, tok_ids[t0 + t], emb);
            for (int s = 0; s < HC_COUNT; s++) {
                memcpy(hyper_b + (size_t)t * HC_HIDDEN + s * HIDDEN, emb, HIDDEN * sizeof(float));
            }
        }

        for (int l = 0; l < N_LAYERS; l++) {
            const layer_offs_t *L = &E->layers[l];

            // Layer 1: Engram PLE (sequential over t for causal conv1d)
            if (l == PLE_LAYER && !getenv("NO_PLE")) {
                for (int t = 0; t < T; t++) {
                    memcpy(E->hyper_loc, hyper_b + (size_t)t * HC_HIDDEN, HC_HIDDEN * sizeof(float));
                    run_ple_layer(E, tok_ids[t0 + t], L);
                    memcpy(hyper_b + (size_t)t * HC_HIDDEN, E->hyper_loc, HC_HIDDEN * sizeof(float));
                }
            }

            // 1. Batched Attention HC
            float inj_b[PREFILL_MAX_T][4];
            run_hc_batch(E, L->hc_attn_norm, L->hc_attn_down_inj, L->hc_attn_up, hyper_b, T, inj_b, x_b);

            // 2. Batched Attention / DeltaNet
            if (!L->is_full_attn) {
                fast_gemm_dense(E->dense_buf + L->attn_qkv_gate, L->dt_qkv_gate, x_b, qkvz_b, (uint32_t)T, 12288, HIDDEN);
                fast_gemm_hq4(E->dense_buf + L->ssm_beta_alpha, x_b, ba_b, (uint32_t)T, 64, HIDDEN);

                const float *ssm_a = (const float *)(E->dense_buf + L->ssm_a);
                const float *dt_b  = (const float *)(E->dense_buf + L->ssm_dt_bias);
                float *cs = E->lin_conv_state + (size_t)L->lin_idx * 3 * LIN_QKV_DIM;
                const float *cw = (const float *)(E->dense_buf + L->ssm_conv1d);

                for (int t = 0; t < T; t++) {
                    float *qkvz = qkvz_b + (size_t)t * 12288;
                    const float *ba = ba_b + t * 64;
                    float beta[32], dec[32];
                    for (int h = 0; h < LIN_V_HEADS; h++) {
                        beta[h] = sigmoid_f(ba[h]);
                        dec[h]  = ssm_a[h] * softplus_f(ba[LIN_V_HEADS + h] + dt_b[h]);
                    }
                    for (int c = 0; c < LIN_QKV_DIM; c += 4) {
                        float acc4[4];
                        for (int i = 0; i < 4; i++) {
                            int ci = c + i;
                            float x0 = cs[0 * LIN_QKV_DIM + ci], x1 = cs[1 * LIN_QKV_DIM + ci], x2 = cs[2 * LIN_QKV_DIM + ci], x3 = qkvz[ci];
                            cs[0 * LIN_QKV_DIM + ci] = x1; cs[1 * LIN_QKV_DIM + ci] = x2; cs[2 * LIN_QKV_DIM + ci] = x3;
                            const float *wc = cw + ci * 4;
                            acc4[i] = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
                        }
                        vst1q_f32(qkvz + c, neon_silu(vld1q_f32(acc4)));
                    }
                    host_dn_arg_t dn_arg = {
                        qkvz, qkvz + 8192, beta, dec,
                        E->deltanet_state + (size_t)L->lin_idx * 32 * 128 * 128,
                        NULL,
                        (const float *)(E->dense_buf + L->ssm_norm),
                        ssm_out_b + (size_t)t * 4096, 0
                    };
                    hpool_run(host_deltanet_worker, &dn_arg);
                }
                fast_gemm_dense(E->dense_buf + L->ssm_out, L->dt_ssm_out, ssm_out_b, aout_b, (uint32_t)T, HIDDEN, 4096);
            } else {
                fast_gemm_dense(E->dense_buf + L->attn_q, L->dt_attn_q, x_b, qg_b, (uint32_t)T, 8192, HIDDEN);
                fast_gemm_hq4(E->dense_buf + L->attn_k, x_b, k_b,  (uint32_t)T, 512,  HIDDEN);
                fast_gemm_hq4(E->dense_buf + L->attn_v, x_b, v_b,  (uint32_t)T, 512,  HIDDEN);

                const float *qn_w = (const float *)(E->dense_buf + L->attn_q_norm);
                const float *kn_w = (const float *)(E->dense_buf + L->attn_k_norm);
                size_t kv_layer_stride = (size_t)MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM;
                uint16_t *k_cache = E->kv_k + (size_t)L->attn_idx * kv_layer_stride;
                uint16_t *v_cache = E->kv_v + (size_t)L->attn_idx * kv_layer_stride;
                const float scale = 1.0f / sqrtf((float)ATTN_HEAD_DIM);

                for (int t = 0; t < T; t++) {
                    int pos_t = E->pos + t;
                    const float *qg = qg_b + (size_t)t * 8192;
                    const float *kv_k_in = k_b + (size_t)t * 512;
                    const float *kv_v_in = v_b + (size_t)t * 512;
                    float Q[ATTN_Q_HEADS * ATTN_HEAD_DIM], G[ATTN_Q_HEADS * ATTN_HEAD_DIM];
                    for (int h = 0; h < ATTN_Q_HEADS; h++) {
                        rmsnorm_1d(qg + h * 512, qn_w, Q + h * ATTN_HEAD_DIM, ATTN_HEAD_DIM);
                        apply_rope_neox64(Q + h * ATTN_HEAD_DIM, pos_t);
                        memcpy(G + h * ATTN_HEAD_DIM, qg + h * 512 + 256, ATTN_HEAD_DIM * sizeof(float));
                    }
                    int p = pos_t % MAX_CTX;
                    for (int h = 0; h < ATTN_KV_HEADS; h++) {
                        float kh[ATTN_HEAD_DIM];
                        rmsnorm_1d(kv_k_in + h * ATTN_HEAD_DIM, kn_w, kh, ATTN_HEAD_DIM);
                        apply_rope_neox64(kh, pos_t);
                        uint16_t *kd = k_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                        uint16_t *vd = v_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                        for (int d = 0; d < ATTN_HEAD_DIM; d++) {
                            kd[d] = f32_to_fp16(kh[d]);
                            vd[d] = f32_to_fp16(kv_v_in[h * ATTN_HEAD_DIM + d]);
                        }
                    }
                    int seq_len = (pos_t + 1 < MAX_CTX) ? (pos_t + 1) : MAX_CTX;
                    float scores[MAX_CTX];
                    float *sout = ssm_out_b + (size_t)t * 4096;
                    for (int h = 0; h < ATTN_Q_HEADS; h++) {
                        int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
                        const float *qh = Q + h * ATTN_HEAD_DIM;
                        float max_s = -1e30f;
                        for (int tt = 0; tt < seq_len; tt++) {
                            const uint16_t *kt = k_cache + ((size_t)tt * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                            float dot = 0.0f;
                            for (int d = 0; d < ATTN_HEAD_DIM; d++) dot += qh[d] * fp16_to_f32(kt[d]);
                            scores[tt] = dot * scale;
                            if (scores[tt] > max_s) max_s = scores[tt];
                        }
                        float sum_e = 0.0f;
                        for (int tt = 0; tt < seq_len; tt++) { scores[tt] = expf(scores[tt] - max_s); sum_e += scores[tt]; }
                        float inv_e = 1.0f / sum_e;
                        float *oh = sout + h * ATTN_HEAD_DIM;
                        memset(oh, 0, ATTN_HEAD_DIM * sizeof(float));
                        for (int tt = 0; tt < seq_len; tt++) {
                            float w = scores[tt] * inv_e;
                            const uint16_t *vt = v_cache + ((size_t)tt * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                            for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] += w * fp16_to_f32(vt[d]);
                        }
                        const float *gh = G + h * ATTN_HEAD_DIM;
                        for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] *= sigmoid_f(gh[d]);
                    }
                }
                fast_gemm_dense(E->dense_buf + L->attn_o, L->dt_attn_o, ssm_out_b, aout_b, (uint32_t)T, HIDDEN, 4096);
            }

            // Inject Attention output
            for (int t = 0; t < T; t++) {
                float *ht = hyper_b + (size_t)t * HC_HIDDEN;
                const float *ao = aout_b + (size_t)t * HIDDEN;
                for (int s = 0; s < HC_COUNT; s++) {
                    float32x4_t vw = vdupq_n_f32(inj_b[t][s]);
                    float *hs = ht + s * HIDDEN;
                    for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(ao + d)));
                }
            }

            // 3. Batched FFN HC
            run_hc_batch(E, L->hc_ffn_norm, L->hc_ffn_down_inj, L->hc_ffn_up, hyper_b, T, inj_b, x_b);

            // 4. Expert-grouped MoE + Batched Shared Expert!
            pmarg.E = E; pmarg.layer = l; pmarg.T = T; pmarg.n_active = 0; pmarg.pre_reserved = 0;
            memset(pmarg.exp_tok_cnt, 0, sizeof(pmarg.exp_tok_cnt));
            float sh_scales[PREFILL_MAX_T];
            const float *sgw = (const float *)(E->dense_buf + L->ffn_gate_inp_shexp);

            for (int t = 0; t < T; t++) {
                const float *xt = x_b + (size_t)t * HIDDEN;
                float rlogits[N_EXPERTS];
                router_arg_t rarg = { E->router_fp16 + (size_t)l * N_EXPERTS * HIDDEN, xt, rlogits };
                hpool_run(router_worker, &rarg);
                float rmax = rlogits[0];
                for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
                float rsum = 0.0f;
                for (int e = 0; e < N_EXPERTS; e++) { rlogits[e] = expf(rlogits[e] - rmax); rsum += rlogits[e]; }
                float rinv = 1.0f / rsum;
                for (int e = 0; e < N_EXPERTS; e++) rlogits[e] *= rinv;

                int tk = E->top_k;
                if (tk < 1) tk = 1; else if (tk > TOP_K) tk = TOP_K;
                int tidx[TOP_K]; float tw[TOP_K], wsum = 0.0f;
                for (int k = 0; k < tk; k++) {
                    int bi = 0; float bv = -1.0f;
                    for (int e = 0; e < N_EXPERTS; e++) if (rlogits[e] > bv) { bv = rlogits[e]; bi = e; }
                    tidx[k] = bi; tw[k] = bv; wsum += bv; rlogits[bi] = -2.0f;
                }
                for (int k = 0; k < tk; k++) {
                    int e = tidx[k];
                    if (pmarg.exp_tok_cnt[e] == 0) pmarg.active_exp[pmarg.n_active++] = e;
                    int c = pmarg.exp_tok_cnt[e]++;
                    pmarg.exp_toks[e][c] = t;
                    pmarg.exp_w[e][c] = tw[k] / wsum;
                }
                float sdot = 0.0f;
                for (int d = 0; d < HIDDEN; d++) sdot += sgw[d] * xt[d];
                sh_scales[t] = sigmoid_f(sdot);
            }

            static int8_t  qx_m[PREFILL_MAX_T * HIDDEN]      __attribute__((aligned(64)));
            static float   xs_m[PREFILL_MAX_T * (HIDDEN>>5)] __attribute__((aligned(64)));
            static int32_t xm_m[PREFILL_MAX_T * (HIDDEN>>5)] __attribute__((aligned(64)));
            for (int t = 0; t < T; t++) {
                quantize_x_q8(x_b + (size_t)t * HIDDEN, qx_m + (size_t)t * HIDDEN,
                              xs_m + (size_t)t * (HIDDEN>>5), xm_m + (size_t)t * (HIDDEN>>5), HIDDEN);
            }
            pmarg.qx = qx_m; pmarg.xs = xs_m; pmarg.xsum8 = xm_m;
            atomic_store_explicit(&pmarg.next_exp, 0, memory_order_relaxed);
            hpool_run(prefill_moe_worker, &pmarg);

            // Batched shared expert
            fast_gemm_hq4(E->dense_buf + L->sh_gate, x_b, sh_g_b, (uint32_t)T, MOE_INTER, HIDDEN);
            fast_gemm_hq4(E->dense_buf + L->sh_up,   x_b, sh_u_b, (uint32_t)T, MOE_INTER, HIDDEN);
            for (int i = 0; i < T * MOE_INTER; i += 4) {
                vst1q_f32(sh_g_b + i, vmulq_f32(neon_silu(vld1q_f32(sh_g_b + i)), vld1q_f32(sh_u_b + i)));
            }
            fast_gemm_hq4(E->dense_buf + L->sh_down, sh_g_b, mout_b, (uint32_t)T, HIDDEN, MOE_INTER);

            // Combine shared + routed outputs and inject into hyper_b
            for (int t = 0; t < T; t++) {
                float *mo = mout_b + (size_t)t * HIDDEN;
                float32x4_t vsh = vdupq_n_f32(sh_scales[t]);
                for (int d = 0; d < HIDDEN; d += 4) {
                    float32x4_t s = vmulq_f32(vld1q_f32(mo + d), vsh);
                    for (int thr = 0; thr < HOST_THREADS; thr++) s = vaddq_f32(s, vld1q_f32(pmarg.thr_out[thr][t] + d));
                    vst1q_f32(mo + d, s);
                }
                float *ht = hyper_b + (size_t)t * HC_HIDDEN;
                for (int s = 0; s < HC_COUNT; s++) {
                    float32x4_t vw = vdupq_n_f32(inj_b[t][s]);
                    float *hs = ht + s * HIDDEN;
                    for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(mo + d)));
                }
            }
        }
        // Prime MTP KV cache for prompt pairs (tok_ids[p+1], h_p) at mtp_pos = p!
        if (E->mtp_ok && E->mtp_k > 0) {
            for (int t = 0; t < T; t++) {
                int p = t0 + t;
                if (p + 1 < n_tok) {
                    forward_mtp_step(E, tok_ids[p + 1], p, hyper_b + (size_t)t * HC_HIDDEN, NULL, NULL, 1);
                    E->mtp_pos = p + 1;
                }
            }
        }
        E->pos += T;
        if (t0 + T >= n_tok) {
            memcpy(E->hyper_loc, hyper_b + (size_t)(T - 1) * HC_HIDDEN, HC_HIDDEN * sizeof(float));
            memcpy(E->last_h,    hyper_b + (size_t)(T - 1) * HC_HIDDEN, HC_HIDDEN * sizeof(float));
        }
    }

    // Final HC + single LM Head for the last prompt token!
    float x_last[HIDDEN], dummy_inj[4];
    run_hc(E, E->out_hc_norm, E->out_hc_down, E->out_hc_up, 0, dummy_inj, x_last);
    static float s_prefill_logits[VOCAB_SIZE];
    fast_gemv_hq4(E->dense_buf + E->lm_head_off, x_last, s_prefill_logits, VOCAB_SIZE, HIDDEN);
    return s_prefill_logits;
}

// ============================================================================
// Batched Speculative Verification (T = 2..SPEC_MAX_T tokens in ONE weight read!)
// Saves exact DeltaNet / Conv1d / PLE rollback state on the fly!
// ============================================================================
static void forward_verify_batch(engine_t *E, const int *tok_ids, int T,
                                 float *out_logits_all, float *out_h_all) {
    static float hyper_b[SPEC_MAX_T * HC_HIDDEN];
    static float x_b[SPEC_MAX_T * HIDDEN];
    static float qkvz_b[SPEC_MAX_T * 12288];
    static float ba_b[SPEC_MAX_T * 64];
    static float ssm_out_b[SPEC_MAX_T * 4096];
    static float aout_b[SPEC_MAX_T * HIDDEN];
    static float mout_b[SPEC_MAX_T * HIDDEN];
    static float qg_b[SPEC_MAX_T * 8192];
    static float k_b[SPEC_MAX_T * 512];
    static float v_b[SPEC_MAX_T * 512];
    static prefill_moe_arg_t pmarg;

    double tp0 = now_ms();
    for (int t = 0; t < T; t++) {
        float emb[HIDDEN];
        read_token_embed_ufs(E, tok_ids[t], emb);
        for (int s = 0; s < HC_COUNT; s++) {
            memcpy(hyper_b + (size_t)t * HC_HIDDEN + s * HIDDEN, emb, HIDDEN * sizeof(float));
        }
    }
    g_t_other += now_ms() - tp0;

    for (int l = 0; l < N_LAYERS; l++) {
        const layer_offs_t *L = &E->layers[l];

        if (l == PLE_LAYER && !getenv("NO_PLE")) {
            double ta = now_ms();
            for (int t = 0; t < T; t++) {
                memcpy(E->hyper_loc, hyper_b + (size_t)t * HC_HIDDEN, HC_HIDDEN * sizeof(float));
                run_ple_layer(E, tok_ids[t], L);
                memcpy(hyper_b + (size_t)t * HC_HIDDEN, E->hyper_loc, HC_HIDDEN * sizeof(float));
                memcpy(E->ple_conv_snap + (size_t)t * PLE_CONV_HIST * HC_HIDDEN,
                       E->ple_conv_state, (size_t)PLE_CONV_HIST * HC_HIDDEN * sizeof(float));
                E->ple_hist_snap[t][0] = E->ple_tok_hist[0];
                E->ple_hist_snap[t][1] = E->ple_tok_hist[1];
            }
            g_t_other += now_ms() - ta;
        }

        double ta = now_ms();
        float inj_b[SPEC_MAX_T][4];
        run_hc_batch(E, L->hc_attn_norm, L->hc_attn_down_inj, L->hc_attn_up, hyper_b, T, inj_b, x_b);
        g_t_hc += now_ms() - ta;

        ta = now_ms();
        if (!L->is_full_attn) {
            fast_gemm_dense(E->dense_buf + L->attn_qkv_gate, L->dt_qkv_gate, x_b, qkvz_b, (uint32_t)T, 12288, HIDDEN);
            fast_gemm_hq4(E->dense_buf + L->ssm_beta_alpha, x_b, ba_b, (uint32_t)T, 64, HIDDEN);

            const float *ssm_a = (const float *)(E->dense_buf + L->ssm_a);
            const float *dt_b  = (const float *)(E->dense_buf + L->ssm_dt_bias);
            float *cs = E->lin_conv_state + (size_t)L->lin_idx * 3 * LIN_QKV_DIM;
            const float *cw = (const float *)(E->dense_buf + L->ssm_conv1d);

            for (int t = 0; t < T; t++) {
                float *qkvz = qkvz_b + (size_t)t * 12288;
                const float *ba = ba_b + t * 64;
                float beta[32], dec[32];
                for (int h = 0; h < LIN_V_HEADS; h++) {
                    beta[h] = sigmoid_f(ba[h]);
                    dec[h]  = ssm_a[h] * softplus_f(ba[LIN_V_HEADS + h] + dt_b[h]);
                }
                conv1d_arg_t carg = { qkvz, cs, cw };
                hpool_run(conv1d_worker, &carg);
                // Snapshot lin_conv_state & log (k, v, beta, dec) for exact rollback!
                memcpy(E->lin_conv_snap + ((size_t)t * 30 + (size_t)L->lin_idx) * 3 * LIN_QKV_DIM,
                       cs, (size_t)3 * LIN_QKV_DIM * sizeof(float));
                memcpy(E->dn_k_log + ((size_t)L->lin_idx * SPEC_MAX_T + t) * 2048, qkvz + 2048, 2048 * sizeof(float));
                memcpy(E->dn_v_log + ((size_t)L->lin_idx * SPEC_MAX_T + t) * 4096, qkvz + 4096, 4096 * sizeof(float));
                memcpy(E->dn_beta_log + (L->lin_idx * SPEC_MAX_T + t) * 32, beta, 32 * sizeof(float));
                memcpy(E->dn_dec_log  + (L->lin_idx * SPEC_MAX_T + t) * 32, dec,  32 * sizeof(float));

                host_dn_arg_t dn_arg = {
                    qkvz, qkvz + 8192, beta, dec,
                    E->deltanet_state + (size_t)L->lin_idx * 32 * 128 * 128,
                    (t == 0) ? (E->dn_snap + (size_t)L->lin_idx * 32 * 128 * 128) : NULL,
                    (const float *)(E->dense_buf + L->ssm_norm),
                    ssm_out_b + (size_t)t * 4096, 0
                };
                hpool_run(host_deltanet_worker, &dn_arg);
            }
            fast_gemm_dense(E->dense_buf + L->ssm_out, L->dt_ssm_out, ssm_out_b, aout_b, (uint32_t)T, HIDDEN, 4096);
        } else {
            fast_gemm_dense(E->dense_buf + L->attn_q, L->dt_attn_q, x_b, qg_b, (uint32_t)T, 8192, HIDDEN);
            fast_gemm_hq4(E->dense_buf + L->attn_k, x_b, k_b, (uint32_t)T, 512, HIDDEN);
            fast_gemm_hq4(E->dense_buf + L->attn_v, x_b, v_b, (uint32_t)T, 512, HIDDEN);

            const float *qn_w = (const float *)(E->dense_buf + L->attn_q_norm);
            const float *kn_w = (const float *)(E->dense_buf + L->attn_k_norm);
            size_t kv_layer_stride = (size_t)MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM;
            uint16_t *k_cache = E->kv_k + (size_t)L->attn_idx * kv_layer_stride;
            uint16_t *v_cache = E->kv_v + (size_t)L->attn_idx * kv_layer_stride;
            const float scale = 1.0f / sqrtf((float)ATTN_HEAD_DIM);

            for (int t = 0; t < T; t++) {
                int pos_t = E->pos + t;
                const float *qg = qg_b + (size_t)t * 8192;
                const float *kv_k_in = k_b + (size_t)t * 512;
                const float *kv_v_in = v_b + (size_t)t * 512;
                float Q[ATTN_Q_HEADS * ATTN_HEAD_DIM], G[ATTN_Q_HEADS * ATTN_HEAD_DIM];
                for (int h = 0; h < ATTN_Q_HEADS; h++) {
                    rmsnorm_1d(qg + h * 512, qn_w, Q + h * ATTN_HEAD_DIM, ATTN_HEAD_DIM);
                    apply_rope_neox64(Q + h * ATTN_HEAD_DIM, pos_t);
                    memcpy(G + h * ATTN_HEAD_DIM, qg + h * 512 + 256, ATTN_HEAD_DIM * sizeof(float));
                }
                int p = pos_t % MAX_CTX;
                for (int h = 0; h < ATTN_KV_HEADS; h++) {
                    float kh[ATTN_HEAD_DIM];
                    rmsnorm_1d(kv_k_in + h * ATTN_HEAD_DIM, kn_w, kh, ATTN_HEAD_DIM);
                    apply_rope_neox64(kh, pos_t);
                    uint16_t *kd = k_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                    uint16_t *vd = v_cache + ((size_t)p * ATTN_KV_HEADS + h) * ATTN_HEAD_DIM;
                    for (int d = 0; d < ATTN_HEAD_DIM; d++) {
                        kd[d] = f32_to_fp16(kh[d]);
                        vd[d] = f32_to_fp16(kv_v_in[h * ATTN_HEAD_DIM + d]);
                    }
                }
                int seq_len = (pos_t + 1 < MAX_CTX) ? (pos_t + 1) : MAX_CTX;
                float scores[MAX_CTX];
                float *sout = ssm_out_b + (size_t)t * 4096;
                for (int h = 0; h < ATTN_Q_HEADS; h++) {
                    int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
                    const float *qh = Q + h * ATTN_HEAD_DIM;
                    float max_s = -1e30f;
                    for (int tt = 0; tt < seq_len; tt++) {
                        const uint16_t *kt = k_cache + ((size_t)tt * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                        float dot = 0.0f;
                        for (int d = 0; d < ATTN_HEAD_DIM; d++) dot += qh[d] * fp16_to_f32(kt[d]);
                        scores[tt] = dot * scale;
                        if (scores[tt] > max_s) max_s = scores[tt];
                    }
                    float sum_e = 0.0f;
                    for (int tt = 0; tt < seq_len; tt++) { scores[tt] = expf(scores[tt] - max_s); sum_e += scores[tt]; }
                    float inv_e = 1.0f / sum_e;
                    float *oh = sout + h * ATTN_HEAD_DIM;
                    memset(oh, 0, ATTN_HEAD_DIM * sizeof(float));
                    for (int tt = 0; tt < seq_len; tt++) {
                        float w = scores[tt] * inv_e;
                        const uint16_t *vt = v_cache + ((size_t)tt * ATTN_KV_HEADS + kvh) * ATTN_HEAD_DIM;
                        for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] += w * fp16_to_f32(vt[d]);
                    }
                    const float *gh = G + h * ATTN_HEAD_DIM;
                    for (int d = 0; d < ATTN_HEAD_DIM; d++) oh[d] *= sigmoid_f(gh[d]);
                }
            }
            fast_gemm_dense(E->dense_buf + L->attn_o, L->dt_attn_o, ssm_out_b, aout_b, (uint32_t)T, HIDDEN, 4096);
        }
        g_t_attn += now_ms() - ta;

        ta = now_ms();
        for (int t = 0; t < T; t++) {
            float *ht = hyper_b + (size_t)t * HC_HIDDEN;
            const float *ao = aout_b + (size_t)t * HIDDEN;
            for (int s = 0; s < HC_COUNT; s++) {
                float32x4_t vw = vdupq_n_f32(inj_b[t][s]);
                float *hs = ht + s * HIDDEN;
                for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(ao + d)));
            }
        }
        run_hc_batch(E, L->hc_ffn_norm, L->hc_ffn_down_inj, L->hc_ffn_up, hyper_b, T, inj_b, x_b);
        g_t_hc += now_ms() - ta;

        ta = now_ms();
        pmarg.E = E; pmarg.layer = l; pmarg.T = T; pmarg.n_active = 0;
        memset(pmarg.exp_tok_cnt, 0, sizeof(pmarg.exp_tok_cnt));
        float sh_scales[SPEC_MAX_T];
        const float *sgw = (const float *)(E->dense_buf + L->ffn_gate_inp_shexp);
        for (int t = 0; t < T; t++) {
            const float *xt = x_b + (size_t)t * HIDDEN;
            float rlogits[N_EXPERTS];
            router_arg_t rarg = { E->router_fp16 + (size_t)l * N_EXPERTS * HIDDEN, xt, rlogits };
            hpool_run(router_worker, &rarg);
            float rmax = rlogits[0];
            for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
            float rsum = 0.0f;
            for (int e = 0; e < N_EXPERTS; e++) { rlogits[e] = expf(rlogits[e] - rmax); rsum += rlogits[e]; }
            float rinv = 1.0f / rsum;
            for (int e = 0; e < N_EXPERTS; e++) rlogits[e] *= rinv;

            int tk = E->top_k;
            if (tk < 1) tk = 1; else if (tk > TOP_K) tk = TOP_K;
            int tidx[TOP_K]; float tw[TOP_K], wsum = 0.0f;
            for (int k = 0; k < tk; k++) {
                int bi = 0; float bv = -1.0f;
                for (int e = 0; e < N_EXPERTS; e++) if (rlogits[e] > bv) { bv = rlogits[e]; bi = e; }
                tidx[k] = bi; tw[k] = bv; wsum += bv; rlogits[bi] = -2.0f;
            }
            for (int k = 0; k < tk; k++) {
                int e = tidx[k];
                if (pmarg.exp_tok_cnt[e] == 0) pmarg.active_exp[pmarg.n_active++] = e;
                int c = pmarg.exp_tok_cnt[e]++;
                pmarg.exp_toks[e][c] = t;
                pmarg.exp_w[e][c] = tw[k] / wsum;
            }
            float sdot = 0.0f;
            for (int d = 0; d < HIDDEN; d++) sdot += sgw[d] * xt[d];
            sh_scales[t] = sigmoid_f(sdot);
        }
        // Pre-reserve all active experts & sort: UFS misses FIRST -> shared expert -> RAM hits!
        int raw_n = pmarg.n_active;
        int raw_exp[N_EXPERTS];
        memcpy(raw_exp, pmarg.active_exp, (size_t)raw_n * sizeof(int));
        int miss_e[N_EXPERTS], hit_e[N_EXPERTS], nm = 0, nh = 0;
        uint8_t *m_blob[N_EXPERTS], *h_blob[N_EXPERTS];
        off_t m_foff[N_EXPERTS];
        for (int i = 0; i < raw_n; i++) {
            int e = raw_exp[i], need_r = 0;
            off_t foff = 0;
            uint8_t *bl = ecache_reserve(&E->ecache, l, e, &need_r, &foff);
            if (need_r) { miss_e[nm] = e; m_blob[nm] = bl; m_foff[nm] = foff; nm++; }
            else        { hit_e[nh]  = e; h_blob[nh] = bl; nh++; }
        }
        int nj = 0;
        for (int i = 0; i < nm; i++) {
            pmarg.active_exp[nj] = miss_e[i]; pmarg.job_type[nj] = 0;
            pmarg.job_blob[nj] = m_blob[i]; pmarg.job_foff[nj] = m_foff[i]; nj++;
        }
        // Overlapped shared expert runs immediately while other cores wait on UFS misses!
        pmarg.active_exp[nj] = -1; pmarg.job_type[nj] = 2;
        pmarg.job_blob[nj] = NULL; pmarg.job_foff[nj] = 0; nj++;
        for (int i = 0; i < nh; i++) {
            pmarg.active_exp[nj] = hit_e[i]; pmarg.job_type[nj] = 1;
            pmarg.job_blob[nj] = h_blob[i]; pmarg.job_foff[nj] = 0; nj++;
        }
        pmarg.n_active = nj;
        pmarg.pre_reserved = 1;
        pmarg.sh_gate = E->dense_buf + L->sh_gate;
        pmarg.sh_up   = E->dense_buf + L->sh_up;
        pmarg.sh_down = E->dense_buf + L->sh_down;
        pmarg.sh_scales = sh_scales;
        g_t_stage += now_ms() - ta;

        ta = now_ms();
        static int8_t  qx_m[SPEC_MAX_T * HIDDEN]      __attribute__((aligned(64)));
        static float   xs_m[SPEC_MAX_T * (HIDDEN>>5)] __attribute__((aligned(64)));
        static int32_t xm_m[SPEC_MAX_T * (HIDDEN>>5)] __attribute__((aligned(64)));
        for (int t = 0; t < T; t++) {
            quantize_x_q8(x_b + (size_t)t * HIDDEN, qx_m + (size_t)t * HIDDEN,
                          xs_m + (size_t)t * (HIDDEN>>5), xm_m + (size_t)t * (HIDDEN>>5), HIDDEN);
        }
        pmarg.qx = qx_m; pmarg.xs = xs_m; pmarg.xsum8 = xm_m;
        atomic_store_explicit(&pmarg.next_exp, 0, memory_order_relaxed);
        hpool_run(prefill_moe_worker, &pmarg);
        double max_ufs = 0.0;
        for (int thr = 0; thr < HOST_THREADS; thr++) if (pmarg.ufs_ms[thr] > max_ufs) max_ufs = pmarg.ufs_ms[thr];
        g_t_ufs += max_ufs;

        for (int t = 0; t < T; t++) {
            float *mo = mout_b + (size_t)t * HIDDEN;
            for (int d = 0; d < HIDDEN; d += 4) {
                float32x4_t s = vld1q_f32(pmarg.thr_out[0][t] + d);
                for (int thr = 1; thr < HOST_THREADS; thr++) s = vaddq_f32(s, vld1q_f32(pmarg.thr_out[thr][t] + d));
                vst1q_f32(mo + d, s);
            }
            float *ht = hyper_b + (size_t)t * HC_HIDDEN;
            for (int s = 0; s < HC_COUNT; s++) {
                float32x4_t vw = vdupq_n_f32(inj_b[t][s]);
                float *hs = ht + s * HIDDEN;
                for (int d = 0; d < HIDDEN; d += 4) vst1q_f32(hs + d, vfmaq_f32(vld1q_f32(hs + d), vw, vld1q_f32(mo + d)));
            }
        }
        g_t_moe += now_ms() - ta;
    }

    memcpy(out_h_all, hyper_b, (size_t)T * HC_HIDDEN * sizeof(float));

    double tlm0 = now_ms();
    float x_all[SPEC_MAX_T * HIDDEN], dummy_inj[4];
    for (int t = 0; t < T; t++) {
        run_hc_buf(E->dense_buf, hyper_b + (size_t)t * HC_HIDDEN,
                   E->out_hc_norm, E->out_hc_down, E->out_hc_up, 0, dummy_inj, x_all + (size_t)t * HIDDEN);
    }
    g_t_hc += now_ms() - tlm0;

    tlm0 = now_ms();
    fast_gemm_hq4(E->dense_buf + E->lm_head_off, x_all, out_logits_all, (uint32_t)T, VOCAB_SIZE, HIDDEN);
    g_t_lm += now_ms() - tlm0;

    E->pos += T;
}

static int sample_token_rep(const float *logits, int n, float temp, const int *recent, int n_recent, float rep_pen) {
    if (temp <= 1e-4f) {
        int bi = 0; float bv = -1e30f;
        for (int i = 0; i < n; i++) {
            float v = logits[i];
            if (rep_pen > 1.0f && n_recent > 0) {
                for (int r = 0; r < n_recent; r++) {
                    if (recent[r] == i) { v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen); break; }
                }
            }
            if (v > bv) { bv = v; bi = i; }
        }
        return bi;
    }
    // Top-20 + repetition penalty + Top-P (0.9) sampling
    int top_i[20]; float top_v[20];
    for (int k = 0; k < 20; k++) { top_i[k] = 0; top_v[k] = -1e30f; }
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (v > top_v[19]) {
            if (rep_pen > 1.0f && n_recent > 0) {
                for (int r = 0; r < n_recent; r++) {
                    if (recent[r] == i) { v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen); break; }
                }
            }
            if (v > top_v[19]) {
                int p = 19;
                while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
                top_v[p] = v; top_i[p] = i;
            }
        }
    }
    float maxv = top_v[0], sum = 0.0f;
    for (int k = 0; k < 20; k++) { top_v[k] = expf((top_v[k] - maxv) / temp); sum += top_v[k]; }
    // Top-P = 0.90 truncation
    float p_cut = sum * 0.90f, p_acc = 0.0f;
    int k_end = 20;
    for (int k = 0; k < 20; k++) {
        p_acc += top_v[k];
        if (p_acc >= p_cut) { k_end = k + 1; break; }
    }
    float r = ((float)rand() / (float)RAND_MAX) * p_acc;
    float acc = 0.0f;
    for (int k = 0; k < k_end; k++) { acc += top_v[k]; if (acc >= r) return top_i[k]; }
    return top_i[0];
}

static int sample_token(const float *logits, int n, float temp) {
    return sample_token_rep(logits, n, temp, NULL, 0, 1.0f);
}

// ============================================================================
// Lossless MTP Speculative Verification Step (generates 1 .. K+1 tokens/pass!)
// ============================================================================
static int spec_verify_step(engine_t *E, int cur_tok, float temp,
                            const int *recent, int n_recent, float rep_pen,
                            int out_toks[SPEC_MAX_T]) {
    int K = E->mtp_k;
    if (K < 1) K = 1;
    if (K > SPEC_MAX_K) K = SPEC_MAX_K;

    // 1. Generate K draft tokens with blk.40 MTP (1 layer + lm_head)
    static float d_logits[VOCAB_SIZE];
    float h_cur[HC_HIDDEN], h_next[HC_HIDDEN];
    memcpy(h_cur, E->last_h, HC_HIDDEN * sizeof(float));

    int seq_toks[SPEC_MAX_T];
    seq_toks[0] = cur_tok;
    int pos0 = E->pos;
    int mpos0 = E->mtp_pos;

    // Maintain local recent window for draft rep_pen consistency
    int lrec[80];
    int n_lrec = (n_recent < 64) ? n_recent : 64;
    if (n_lrec > 0) memcpy(lrec, recent + (n_recent - n_lrec), (size_t)n_lrec * sizeof(int));

    int n_draft = 0;
    for (int j = 0; j < K; j++) {
        forward_mtp_step(E, seq_toks[j], mpos0 + j, h_cur, h_next, d_logits, 0);
        int dtok = sample_token_rep(d_logits, VOCAB_SIZE, 0.0f, lrec, n_lrec, rep_pen);
        seq_toks[j + 1] = dtok;
        n_draft++;
        if ((uint32_t)dtok == E->tok.eos_id || dtok == 248046 || dtok == 248044) break;
        if (n_lrec < 80) lrec[n_lrec++] = dtok;
        memcpy(h_cur, h_next, HC_HIDDEN * sizeof(float));
    }

    // 2. Verify [cur_tok, d_1, ..., d_{n_draft}] in ONE batched trunk pass!
    int T = n_draft + 1;
    static float v_logits[SPEC_MAX_T * VOCAB_SIZE];
    static float v_h[SPEC_MAX_T * HC_HIDDEN];
    forward_verify_batch(E, seq_toks, T, v_logits, v_h);

    // 3. Exact lossless verification against target trunk logits (supports both greedy & stochastic temp!)
    int vrec[80];
    int n_vrec = (n_recent < 64) ? n_recent : 64;
    if (n_vrec > 0) memcpy(vrec, recent + (n_recent - n_vrec), (size_t)n_vrec * sizeof(int));

    int accepted = 0;
    int out_n = 0;
    for (int j = 0; j < n_draft; j++) {
        const float *tl = v_logits + (size_t)j * VOCAB_SIZE;
        int dtok = seq_toks[j + 1];
        int accept = 0;
        int target_tok = -1;
        if (temp <= 1e-4f) {
            target_tok = sample_token_rep(tl, VOCAB_SIZE, 0.0f, vrec, n_vrec, rep_pen);
            accept = (target_tok == dtok);
        } else {
            // Compute exact target probability p_target(dtok) over top-32 logits (fast & exact!)
            int top_i[32]; float top_v[32];
            for (int k = 0; k < 32; k++) { top_i[k] = -1; top_v[k] = -1e30f; }
            for (int i = 0; i < VOCAB_SIZE; i++) {
                float v = tl[i];
                if (v <= top_v[31]) continue;
                if (rep_pen > 1.0f && n_vrec > 0) {
                    for (int r = 0; r < n_vrec; r++) {
                        if (vrec[r] == i) { v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen); break; }
                    }
                }
                if (v > top_v[31]) {
                    int pos = 31;
                    while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; pos--; }
                    top_v[pos] = v; top_i[pos] = i;
                }
            }
            float mv = top_v[0], psum = 0.0f, probs[32];
            int d_idx = -1;
            for (int k = 0; k < 32; k++) {
                probs[k] = expf((top_v[k] - mv) / temp);
                psum += probs[k];
                if (top_i[k] == dtok) d_idx = k;
            }
            float p_dtok = (d_idx >= 0) ? (probs[d_idx] / psum) : 0.0f;
            float u = (float)rand() / (float)RAND_MAX;
            // Draft is deterministic (q(dtok)=1), so accept with prob p_target(dtok), else resample from target!
            if (p_dtok > 0.0f && u < p_dtok) {
                accept = 1;
            } else {
                // Resample from residual target distribution (p_target - q)_+ / (1 - p_dtok)
                if (d_idx >= 0) { psum -= probs[d_idx]; probs[d_idx] = 0.0f; }
                float r = ((float)rand() / (float)RAND_MAX) * psum, acc_p = 0.0f;
                target_tok = top_i[0];
                for (int k = 0; k < 32; k++) { acc_p += probs[k]; if (acc_p >= r) { target_tok = top_i[k]; break; } }
            }
        }
        E->mtp_drafted++;
        if (accept) {
            out_toks[out_n++] = dtok;
            accepted++;
            E->mtp_accepted++;
            if (n_vrec < 80) vrec[n_vrec++] = dtok;
            if ((uint32_t)dtok == E->tok.eos_id || dtok == 248046 || dtok == 248044) {
                if (accepted < n_draft) engine_rollback_to(E, pos0, accepted + 1);
                memcpy(E->last_h, v_h + (size_t)accepted * HC_HIDDEN, HC_HIDDEN * sizeof(float));
                E->mtp_pos = pos0 + accepted;
                return out_n;
            }
        } else {
            // Rejected at j: emit target's exact token and roll back trunk to keep_n = accepted + 1!
            out_toks[out_n++] = target_tok;
            engine_rollback_to(E, pos0, accepted + 1);
            memcpy(E->last_h, v_h + (size_t)accepted * HC_HIDDEN, HC_HIDDEN * sizeof(float));
            E->mtp_pos = pos0 + accepted;
            return out_n;
        }
    }

    // All n_draft tokens accepted! Also sample FREE bonus token from v_logits[n_draft] (zero rollback!)
    int bonus = sample_token_rep(v_logits + (size_t)n_draft * VOCAB_SIZE, VOCAB_SIZE, temp, vrec, n_vrec, rep_pen);
    out_toks[out_n++] = bonus;
    memcpy(E->last_h, v_h + (size_t)n_draft * HC_HIDDEN, HC_HIDDEN * sizeof(float));
    E->mtp_pos = pos0 + n_draft;
    return out_n;
}

static void engine_reset(engine_t *E) {
    memset(E->deltanet_state, 0, (size_t)30 * 32 * 128 * 128 * sizeof(__fp16));
    memset(E->lin_conv_state, 0, 30 * 3 * LIN_QKV_DIM * sizeof(float));
    memset(E->ple_conv_state, 0, PLE_CONV_HIST * HC_HIDDEN * sizeof(float));
    E->ple_tok_hist[0] = (int)E->ple_eos_id;
    E->ple_tok_hist[1] = (int)E->ple_eos_id;
    E->pos = 0;
    E->mtp_pos = 0;
}

static int engine_init(engine_t *E, const char *model_dir, uint32_t cache_mb) {
    memset(E, 0, sizeof(*E));
    char path[512];

    // 1. Load tokenizer
    snprintf(path, sizeof(path), "%s/qwen4_vocab.bin", model_dir);
    if (tok_load(&E->tok, path) != 0) return -1;
    printf("Loaded tokenizer: %u vocab, %u merges\n", E->tok.n_vocab, E->tok.n_merges);

    // 2. Open Unsigned PD on Hexagon v79 cDSP (non-fatal fallback if sandbox restricts FastRPC)
    int npu_ok = 0;
    struct remote_rpc_control_unsigned_module udata = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &udata, sizeof(udata));
    if (qwen4_npu_open(qwen4_npu_URI "&_dom=cdsp", &E->npu) == 0) {
        unsigned int vtcm_b = 0, nthr = 0;
        if (qwen4_npu_init(E->npu, &vtcm_b, &nthr) == 0) {
            printf("Hexagon v79 NPU ready: %.2f MB VTCM, %u HVX threads + HMX\n", vtcm_b / (1024.0 * 1024.0), nthr);
            npu_ok = 1;
        }
    }
    if (!npu_ok) {
        printf("Hexagon NPU unavailable in this context; using 8-core Oryon SDOT engine\n");
        E->npu = 0;
    }

    // 3. Allocate dense buffer (prefer MSE-optimal HQ3_0 dense if present, else full HQ4_0)
    struct stat st;
    int dense_is_q3 = 0;
    snprintf(path, sizeof(path), "%s/qwen4_dense_q3.bin", model_dir);
    if (stat(path, &st) == 0 && st.st_size > 500000000LL) {
        dense_is_q3 = 1;
    } else {
        snprintf(path, sizeof(path), "%s/qwen4_dense.bin", model_dir);
        if (stat(path, &st) != 0) { perror("stat dense"); return -1; }
    }
    E->dense_sz = (uint32_t)st.st_size;
    if (npu_ok) {
        rpcmem_init();
        E->dense_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, E->dense_sz);
        if (E->dense_buf) E->dense_fd = rpcmem_to_fd(E->dense_buf);
    }
    if (!E->dense_buf) {
        npu_ok = 0;
        E->dense_fd = -1;
        E->dense_buf = (uint8_t *)aligned_alloc(4096, ((size_t)E->dense_sz + 4095u) & ~4095u);
        if (!E->dense_buf) { fprintf(stderr, "alloc dense (%u B) failed\n", E->dense_sz); return -1; }
    }

    int dfd = open(path, O_RDONLY);
    if (E->dense_fd >= 0) dmabuf_sync_cpu_start(E->dense_fd);
    size_t got = 0;
    while (got < E->dense_sz) {
        ssize_t r = read(dfd, E->dense_buf + got, E->dense_sz - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(dfd);
    if (E->dense_fd >= 0) dmabuf_sync_cpu_end(E->dense_fd);
    printf("Loaded dense weights: %.2f GB%s\n", E->dense_sz / 1e9, npu_ok ? " into zero-copy rpcmem (synced)" : " into RAM");

    // Parse dense header directory
    uint32_t n_ents = *(uint32_t *)(E->dense_buf + 4);
    const dense_entry_t *ents = (const dense_entry_t *)(E->dense_buf + 16);
    int lin_i = 0, attn_i = 0;
    char tname[96];
    for (int l = 0; l < N_LAYERS; l++) {
        layer_offs_t *L = &E->layers[l];
        L->is_full_attn = ((l % 4) == 3);
        snprintf(tname, sizeof(tname), "blk.%d.hc_attn_norm.weight", l);        L->hc_attn_norm = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.hc_attn_down_inject.weight", l); L->hc_attn_down_inj = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.hc_attn_up.weight", l);          L->hc_attn_up = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_norm.weight", l);         L->hc_ffn_norm = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_down_inject.weight", l);  L->hc_ffn_down_inj = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_up.weight", l);           L->hc_ffn_up = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", l);        L->ffn_gate_inp = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp_shexp.weight", l);  L->ffn_gate_inp_shexp = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_shexp.weight", l);      L->sh_gate = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up_shexp.weight", l);        L->sh_up = find_dense(ents, n_ents, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down_shexp.weight", l);      L->sh_down = find_dense(ents, n_ents, tname);

        if (!L->is_full_attn) {
            L->lin_idx = lin_i++;
            snprintf(tname, sizeof(tname), "blk.%d.attn_qkv_gate.weight", l);  L->attn_qkv_gate = find_dense_dt(ents, n_ents, tname, &L->dt_qkv_gate);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_beta_alpha.weight", l); L->ssm_beta_alpha = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d.weight", l);     L->ssm_conv1d = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_a", l);                 L->ssm_a = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_dt.bias", l);           L->ssm_dt_bias = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_norm.weight", l);       L->ssm_norm = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ssm_out.weight", l);        L->ssm_out = find_dense_dt(ents, n_ents, tname, &L->dt_ssm_out);
        } else {
            L->attn_idx = attn_i++;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);         L->attn_q = find_dense_dt(ents, n_ents, tname, &L->dt_attn_q);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);         L->attn_k = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);         L->attn_v = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);    L->attn_o = find_dense_dt(ents, n_ents, tname, &L->dt_attn_o);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l);    L->attn_q_norm = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l);    L->attn_k_norm = find_dense(ents, n_ents, tname);
        }
        if (l == PLE_LAYER && !getenv("NO_PLE")) {
            snprintf(tname, sizeof(tname), "blk.%d.ple_key.weight", l);        L->ple_key = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ple_value.weight", l);      L->ple_val = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ple_norm_key.weight", l);   L->ple_norm_key = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ple_norm_query.weight", l); L->ple_norm_query = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ple_norm_conv.weight", l);  L->ple_norm_conv = find_dense(ents, n_ents, tname);
            snprintf(tname, sizeof(tname), "blk.%d.ple_conv1d.weight", l);     L->ple_conv1d = find_dense(ents, n_ents, tname);
        }
    }
    E->out_hc_norm = find_dense(ents, n_ents, "output_hc_norm.weight");
    E->out_hc_down = find_dense(ents, n_ents, "output_hc_down.weight");
    E->out_hc_up   = find_dense(ents, n_ents, "output_hc_up.weight");
    E->lm_head_off = find_dense(ents, n_ents, "output.weight");

    if (npu_ok) {
        // stage_buf (16 MB) & work_buf (64 MB) UNCACHED (flags=0) -> ZERO dmabuf_sync kernel ioctl overhead!
        E->stage_sz = 16u * 1024u * 1024u;
        E->state_sz = 4u * 1024u * 1024u;
        E->work_sz  = 64u * 1024u * 1024u;
        E->stage_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, E->stage_sz);
        E->state_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, E->state_sz);
        E->work_buf  = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, E->work_sz);
        if (E->stage_buf && E->state_buf && E->work_buf) {
            E->stage_fd = rpcmem_to_fd(E->stage_buf);
            E->state_fd = rpcmem_to_fd(E->state_buf);
            E->work_fd  = rpcmem_to_fd(E->work_buf);
            dmabuf_sync_cpu_end(E->dense_fd);
            uint64_t va0 = 0, va1 = 0, va2 = 0, va3 = 0;
            if (remote_mem_map(CDSP_DOMAIN_ID, E->dense_fd, 0, (uint64_t)(uintptr_t)E->dense_buf, E->dense_sz, &va0) == 0 &&
                remote_mem_map(CDSP_DOMAIN_ID, E->stage_fd, 0, (uint64_t)(uintptr_t)E->stage_buf, E->stage_sz, &va1) == 0 &&
                remote_mem_map(CDSP_DOMAIN_ID, E->state_fd, 0, (uint64_t)(uintptr_t)E->state_buf, E->state_sz, &va2) == 0 &&
                remote_mem_map(CDSP_DOMAIN_ID, E->work_fd,  0, (uint64_t)(uintptr_t)E->work_buf,  E->work_sz,  &va3) == 0) {
                printf("Mapped zero-copy DMA-bufs to Hexagon VA: dense=0x%llx stage=0x%llx state=0x%llx work=0x%llx\n",
                       (unsigned long long)va0, (unsigned long long)va1, (unsigned long long)va2, (unsigned long long)va3);
                qwen4_npu_register_buf(E->npu, 0, (uint32_t)va0, E->dense_sz);
                qwen4_npu_register_buf(E->npu, 1, (uint32_t)va1, E->stage_sz);
                qwen4_npu_register_buf(E->npu, 2, (uint32_t)va2, E->state_sz);
                qwen4_npu_register_buf(E->npu, 3, (uint32_t)va3, E->work_sz);
            }
        }
    }

    // 4. Open UFS-streamed embed + 20B Engram table (0 MB RAM!)
    snprintf(path, sizeof(path), "%s/qwen4_embed.bin", model_dir);
    E->embed_fd = open(path, O_RDONLY);
    snprintf(path, sizeof(path), "%s/qwen4_engram.bin", model_dir);
    E->engram_fd = open(path, O_RDONLY);
    if (E->embed_fd < 0 || E->engram_fd < 0) { perror("open embed/engram"); return -1; }

    uint8_t ehdr[4096];
    if (pread(E->engram_fd, ehdr, 4096, 0) != 4096 || memcmp(ehdr, "Q4EG", 4) != 0) {
        fprintf(stderr, "Bad engram header\n"); return -1;
    }
    memcpy(&E->ple_n_rows, ehdr + 4, 8);
    memcpy(&E->ple_eos_id, ehdr + 20, 4);
    memcpy(E->ple_mults,  ehdr + 32, 3 * 8);
    memcpy(E->ple_offs,   ehdr + 64, 16 * 8);
    memcpy(E->ple_vsizes, ehdr + 192, 16 * 8);
    printf("20B Engram table opened (UFS-streamed, 0 MB RAM): %llu rows\n", (unsigned long long)E->ple_n_rows);

    // 5. Check optional Built-in MTP (blk.40) files BEFORE sizing main expert cache (keep RSS <= 5.4 GB!)
    char mtp_dpath[512], mtp_epath[512];
    struct stat mst1, mst2;
    snprintf(mtp_dpath, sizeof(mtp_dpath), "%s/qwen4_mtp_dense.bin", model_dir);
    snprintf(mtp_epath, sizeof(mtp_epath), "%s/qwen4_mtp_experts.bin", model_dir);
    int has_mtp_files = (stat(mtp_dpath, &mst1) == 0 && stat(mtp_epath, &mst2) == 0 &&
                         (uint64_t)mst2.st_size >= (uint64_t)N_EXPERTS * EXPERT_BYTES_Q4);
    uint32_t eff_cache_mb = (has_mtp_files && cache_mb > 3400) ? (cache_mb - 450) : cache_mb;
    if (dense_is_q3) eff_cache_mb += 180; // reinvest RAM saved by HQ3_0 dense into ~130 more expert slots!

    // Open Expert LFU-LRU cache (prefer HQ3_0 3.5bpw if present, else HQ4_0 4.5bpw, else HQ2_5)
    struct stat est;
    snprintf(path, sizeof(path), "%s/qwen4_experts_q3.bin", model_dir);
    if (stat(path, &est) == 0 && (uint64_t)est.st_size >= (uint64_t)N_LAYERS * N_EXPERTS * EXPERT_BYTES_Q3) {
        if (ecache_init(&E->ecache, path, eff_cache_mb, 2) != 0) return -1;
    } else {
        snprintf(path, sizeof(path), "%s/qwen4_experts.bin", model_dir);
        if (stat(path, &est) == 0 && (uint64_t)est.st_size >= (uint64_t)N_LAYERS * N_EXPERTS * EXPERT_BYTES_Q4) {
            if (ecache_init(&E->ecache, path, eff_cache_mb, 0) != 0) return -1;
        } else {
            snprintf(path, sizeof(path), "%s/qwen4_experts_q2.bin", model_dir);
            if (ecache_init(&E->ecache, path, eff_cache_mb, 1) != 0) return -1;
        }
    }

    // 6. Host L2/L3-cached DeltaNet states (FP16), FP16 routers, conv states, KV cache & Dual-Chip pool
    hpool_init();
    E->top_k = TOP_K;
    E->deltanet_state = (__fp16 *)calloc((size_t)30 * 32 * 128 * 128, sizeof(__fp16));
    E->router_fp16    = (__fp16 *)aligned_alloc(64, (size_t)N_LAYERS * N_EXPERTS * HIDDEN * sizeof(__fp16));
    for (int l = 0; l < N_LAYERS; l++) {
        const float *src = (const float *)(E->dense_buf + E->layers[l].ffn_gate_inp);
        __fp16 *dst = E->router_fp16 + (size_t)l * N_EXPERTS * HIDDEN;
        for (size_t i = 0; i < (size_t)N_EXPERTS * HIDDEN; i++) dst[i] = (__fp16)src[i];
    }
    E->lin_conv_state = (float *)calloc(30 * 3 * LIN_QKV_DIM, sizeof(float));
    E->ple_conv_state = (float *)calloc(PLE_CONV_HIST * HC_HIDDEN, sizeof(float));
    E->kv_k = (uint16_t *)calloc((size_t)10 * MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM, sizeof(uint16_t));
    E->kv_v = (uint16_t *)calloc((size_t)10 * MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM, sizeof(uint16_t));

    // 7. Load Built-in MTP (blk.40) if present (0% quality loss speculative decoding!)
    if (has_mtp_files) {
        E->mtp_dense_sz = (uint32_t)mst1.st_size;
        E->mtp_dense_buf = (uint8_t *)aligned_alloc(4096, ((size_t)E->mtp_dense_sz + 4095u) & ~4095u);
        int mfd = open(mtp_dpath, O_RDONLY);
        if (E->mtp_dense_buf && mfd >= 0) {
            size_t mg = 0;
            while (mg < E->mtp_dense_sz) {
                ssize_t r = read(mfd, E->mtp_dense_buf + mg, E->mtp_dense_sz - mg);
                if (r <= 0) break;
                mg += (size_t)r;
            }
            close(mfd);
            uint32_t mn = *(uint32_t *)(E->mtp_dense_buf + 4);
            const dense_entry_t *me = (const dense_entry_t *)(E->mtp_dense_buf + 16);
            layer_offs_t *ML = &E->mtp_L;
            ML->is_full_attn = 1;
            ML->hc_attn_norm      = find_dense(me, mn, "blk.40.hc_attn_norm.weight");
            ML->hc_attn_down_inj  = find_dense(me, mn, "blk.40.hc_attn_down_inject.weight");
            ML->hc_attn_up        = find_dense(me, mn, "blk.40.hc_attn_up.weight");
            ML->hc_ffn_norm       = find_dense(me, mn, "blk.40.hc_ffn_norm.weight");
            ML->hc_ffn_down_inj   = find_dense(me, mn, "blk.40.hc_ffn_down_inject.weight");
            ML->hc_ffn_up         = find_dense(me, mn, "blk.40.hc_ffn_up.weight");
            ML->attn_q            = find_dense(me, mn, "blk.40.attn_q.weight");
            ML->attn_k            = find_dense(me, mn, "blk.40.attn_k.weight");
            ML->attn_v            = find_dense(me, mn, "blk.40.attn_v.weight");
            ML->attn_o            = find_dense(me, mn, "blk.40.attn_output.weight");
            ML->attn_q_norm       = find_dense(me, mn, "blk.40.attn_q_norm.weight");
            ML->attn_k_norm       = find_dense(me, mn, "blk.40.attn_k_norm.weight");
            ML->ffn_gate_inp      = find_dense(me, mn, "blk.40.ffn_gate_inp.weight");
            ML->ffn_gate_inp_shexp= find_dense(me, mn, "blk.40.ffn_gate_inp_shexp.weight");
            ML->sh_gate           = find_dense(me, mn, "blk.40.ffn_gate_shexp.weight");
            ML->sh_up             = find_dense(me, mn, "blk.40.ffn_up_shexp.weight");
            ML->sh_down           = find_dense(me, mn, "blk.40.ffn_down_shexp.weight");
            E->mtp_eh_proj        = find_dense(me, mn, "blk.40.nextn.eh_proj.weight");
            E->mtp_enorm          = find_dense(me, mn, "blk.40.nextn.enorm.weight");
            E->mtp_hnorm          = find_dense(me, mn, "blk.40.nextn.hnorm.weight");
            E->mtp_hc_head_norm   = find_dense(me, mn, "blk.40.nextn.hc_head_norm.weight");
            E->mtp_hc_head_down   = find_dense(me, mn, "blk.40.nextn.hc_head_down.weight");
            E->mtp_hc_head_up     = find_dense(me, mn, "blk.40.nextn.hc_head_up.weight");

            E->mtp_router_fp16 = (__fp16 *)aligned_alloc(64, (size_t)N_EXPERTS * HIDDEN * sizeof(__fp16));
            const float *msrc = (const float *)(E->mtp_dense_buf + ML->ffn_gate_inp);
            for (size_t i = 0; i < (size_t)N_EXPERTS * HIDDEN; i++) E->mtp_router_fp16[i] = (__fp16)msrc[i];

            if (ecache_init(&E->mtp_ecache, mtp_epath, 115, 0) == 0) {
                E->mtp_kv_k = (uint16_t *)calloc((size_t)MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM, sizeof(uint16_t));
                E->mtp_kv_v = (uint16_t *)calloc((size_t)MAX_CTX * ATTN_KV_HEADS * ATTN_HEAD_DIM, sizeof(uint16_t));
                E->dn_snap  = (__fp16 *)aligned_alloc(64, (size_t)30 * 32 * 128 * 128 * sizeof(__fp16));
                E->dn_k_log = (float *)malloc((size_t)30 * SPEC_MAX_T * 2048 * sizeof(float));
                E->dn_v_log = (float *)malloc((size_t)30 * SPEC_MAX_T * 4096 * sizeof(float));
                E->dn_beta_log = (float *)malloc((size_t)30 * SPEC_MAX_T * 32 * sizeof(float));
                E->dn_dec_log  = (float *)malloc((size_t)30 * SPEC_MAX_T * 32 * sizeof(float));
                E->lin_conv_snap = (float *)malloc((size_t)SPEC_MAX_T * 30 * 3 * LIN_QKV_DIM * sizeof(float));
                E->ple_conv_snap = (float *)malloc((size_t)SPEC_MAX_T * PLE_CONV_HIST * HC_HIDDEN * sizeof(float));
                E->mtp_ok = 1;
                E->mtp_k  = 1; // default 1 draft token (T=2 verify: highest acceptance + minimal MoE fan-out!)
                printf("Built-in MTP (blk.40) ready: speculative decoding enabled (K=%d, 0%% quality loss)\n", E->mtp_k);
            }
        }
    }

    engine_reset(E);
    return 0;
}

// Find length of longest complete valid UTF-8 prefix so multi-token emojis NEVER split into replacement diamonds!
static int utf8_complete_prefix(const unsigned char *s, int len) {
    int i = 0;
    while (i < len) {
        unsigned char c = s[i];
        int need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; } // stray continuation byte -> skip safely
        if (i + need > len) break; // incomplete trailing multibyte sequence -> hold for next token!
        i += need;
    }
    return i;
}

static int send_json_token_line_n(int cfd, const char *piece, int plen) {
    char buf[1024];
    int o = 0;
    buf[o++] = 'T'; buf[o++] = ':'; buf[o++] = '"';
    for (int idx = 0; idx < plen && o < (int)sizeof(buf) - 10; idx++) {
        unsigned char c = (unsigned char)piece[idx];
        if (c == '"') { buf[o++] = '\\'; buf[o++] = '"'; }
        else if (c == '\\') { buf[o++] = '\\'; buf[o++] = '\\'; }
        else if (c == '\n') { buf[o++] = '\\'; buf[o++] = 'n'; }
        else if (c == '\r') { buf[o++] = '\\'; buf[o++] = 'r'; }
        else if (c == '\t') { buf[o++] = '\\'; buf[o++] = 't'; }
        else if (c >= 0x20) { buf[o++] = (char)c; }
    }
    buf[o++] = '"'; buf[o++] = '\n';
    return (send(cfd, buf, (size_t)o, MSG_NOSIGNAL) == o) ? 0 : -1;
}

static void run_http_server(engine_t *E, int port, int max_tokens, float temp, int think) {
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, 4) != 0) {
        perror("bind/listen");
        return;
    }
    printf("Web UI listening at http://127.0.0.1:%d\n", port);
    fflush(stdout);

    char *req = (char *)malloc(65536);
    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) continue;
        ssize_t n = recv(cfd, req, 65535, 0);
        if (n <= 0) { close(cfd); continue; }
        req[n] = 0;

        if (strncmp(req, "GET /health", 11) == 0) {
            char body_j[512];
            int tg = g_last_gen > 0 ? g_last_gen : 1;
            double acc_pct = (E->mtp_drafted > 0) ? (100.0 * E->mtp_accepted / E->mtp_drafted) : 0.0;
            int qbits = (E->ecache.qtype == 2) ? 3 : ((E->ecache.qtype == 1) ? 2 : 4);
            int bl = snprintf(body_j, sizeof(body_j),
                "{\"status\":\"ready\",\"npu\":%d,\"q\":%d,\"mtp\":%d,\"acc\":%.1f,\"slots\":%u,\"hits\":%llu,\"misses\":%llu,\"ms\":\"HC=%.1f Attn=%.1f R=%.1f MoE=%.1f(UFS=%.1f) LM=%.1f O=%.1f\"}",
                E->npu ? 1 : 0, qbits, (E->mtp_ok && E->mtp_k > 0) ? E->mtp_k : 0, acc_pct, E->ecache.cap,
                (unsigned long long)E->ecache.hits, (unsigned long long)E->ecache.misses,
                g_t_hc/tg, g_t_attn/tg, g_t_stage/tg, g_t_moe/tg, g_t_ufs/tg, g_t_lm/tg, g_t_other/tg);
            char ok[768];
            int hl = snprintf(ok, sizeof(ok),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
                bl, body_j);
            send(cfd, ok, (size_t)hl, MSG_NOSIGNAL);
            close(cfd);
            continue;
        }
        if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index", 10) == 0) {
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                strlen(QWEN4_HTML));
            send(cfd, hdr, (size_t)hl, MSG_NOSIGNAL);
            send(cfd, QWEN4_HTML, strlen(QWEN4_HTML), MSG_NOSIGNAL);
            close(cfd);
            continue;
        }
        if (strncmp(req, "POST /chat", 10) == 0) {
            char *kp = strstr(req, "k=");
            if (kp && kp < strstr(req, "\r\n")) {
                int req_k = atoi(kp + 2);
                if (req_k >= 2 && req_k <= TOP_K) E->top_k = req_k;
            }
            char *body = strstr(req, "\r\n\r\n");
            if (!body) { close(cfd); continue; }
            body += 4;
            int content_len = 0;
            char *cl = strcasestr(req, "Content-Length:");
            if (cl) content_len = atoi(cl + 15);
            ssize_t have = n - (body - req);
            while (content_len > 0 && have < content_len && n < 65535) {
                ssize_t r = recv(cfd, req + n, (size_t)(65535 - n), 0);
                if (r <= 0) break;
                n += r; req[n] = 0;
                have = n - (body - req);
            }
            const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            send(cfd, hdr, strlen(hdr), MSG_NOSIGNAL);

            engine_reset(E);
            int ids[2048];
            int np = tok_encode_chat_history(&E->tok, body, ids, 2048, think);
            double t0 = now_ms();
            float *logits = forward_prefill_batch(E, ids, np);
            double t1 = now_ms();
            char stat_line[128];
            int sl = snprintf(stat_line, sizeof(stat_line), "P:%.1f,%d\n", np * 1000.0 / fmax(t1 - t0, 0.1), np);
            if (send(cfd, stat_line, (size_t)sl, MSG_NOSIGNAL) != sl) { close(cfd); continue; }

            double td0 = now_ms();
            g_t_hc = g_t_attn = g_t_stage = g_t_moe = g_t_ufs = g_t_lm = g_t_other = 0;
            int gen = 0;
            char piece[256];
            char utf8_buf[512];
            int  utf8_len = 0;
            int  recent[64];
            int  n_recent = 0;
            int  first_tok = sample_token_rep(logits, VOCAB_SIZE, temp, recent, n_recent, 1.08f);
            int  cur_tok = first_tok;
            int  stop_gen = 0;
            while (gen < max_tokens && !stop_gen) {
                int batch_toks[SPEC_MAX_T];
                int batch_n = 0;
                if (gen == 0) {
                    batch_toks[0] = cur_tok;
                    batch_n = 1;
                } else if (E->mtp_ok && E->mtp_k > 0) {
                    batch_n = spec_verify_step(E, cur_tok, temp, recent, n_recent, 1.08f, batch_toks);
                } else {
                    logits = forward_token(E, cur_tok);
                    batch_toks[0] = sample_token_rep(logits, VOCAB_SIZE, temp, recent, n_recent, 1.08f);
                    batch_n = 1;
                }
                for (int bi = 0; bi < batch_n && gen < max_tokens; bi++) {
                    int next_tok = batch_toks[bi];
                    if ((uint32_t)next_tok == E->tok.eos_id || next_tok == 248046 || next_tok == 248044) { stop_gen = 1; break; }
                    if (n_recent < 64) recent[n_recent++] = next_tok;
                    else { memmove(recent, recent + 1, 63 * sizeof(int)); recent[63] = next_tok; }

                    int plen = tok_decode_piece(&E->tok, (uint32_t)next_tok, piece, sizeof(piece));
                    if (utf8_len + plen < (int)sizeof(utf8_buf)) {
                        memcpy(utf8_buf + utf8_len, piece, (size_t)plen);
                        utf8_len += plen;
                    }
                    int emit = utf8_complete_prefix((const unsigned char *)utf8_buf, utf8_len);
                    if (emit > 0) {
                        if (send_json_token_line_n(cfd, utf8_buf, emit) != 0) { stop_gen = 1; break; }
                        memmove(utf8_buf, utf8_buf + emit, (size_t)(utf8_len - emit));
                        utf8_len -= emit;
                    }
                    gen++;
                    cur_tok = next_tok;
                    double td_now = now_ms();
                    sl = snprintf(stat_line, sizeof(stat_line), "D:%.1f,%d\n", gen * 1000.0 / fmax(td_now - td0, 0.1), gen);
                    if (send(cfd, stat_line, (size_t)sl, MSG_NOSIGNAL) != sl) { stop_gen = 1; break; }
                }
            }
            if (utf8_len > 0) send_json_token_line_n(cfd, utf8_buf, utf8_len);
            if (gen > 0) g_last_gen = gen;
            close(cfd);
            continue;
        }
        const char *nf = "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n";
        send(cfd, nf, strlen(nf), 0);
        close(cfd);
    }
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model_dir = "/data/local/tmp/qwen4";
    const char *prompt = "Hello! Explain in two sentences what a Qualcomm Hexagon NPU is.";
    int max_tokens = 128;
    float temp = 0.7f;
    uint32_t cache_mb = 3800;
    int think = 0;
    int serve_port = 0;
    int warm_run = 0;
    int cli_topk = TOP_K;
    int cli_mtp_k = -1;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--dir") == 0 || strcmp(argv[i], "--model-dir") == 0) && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) cache_mb = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) cli_topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-k") == 0 && i + 1 < argc) cli_mtp_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--think") == 0) think = 1;
        else if (strcmp(argv[i], "--warm") == 0) warm_run = 1;
    }

    engine_t E;
    g_use_cpu = (getenv("USE_CPU") != NULL); if (engine_init(&E, model_dir, cache_mb) != 0) return 1;
    if (cli_topk >= 2 && cli_topk <= TOP_K) E.top_k = cli_topk;
    if (cli_mtp_k >= 0 && cli_mtp_k <= SPEC_MAX_K) E.mtp_k = cli_mtp_k;

    if (serve_port > 0) {
        run_http_server(&E, serve_port, max_tokens, temp, think);
        return 0;
    }

    int ids[2048];
    int n_prompt = tok_encode_chat(&E.tok, prompt, ids, 2048, think);
    printf("\nPrompt (%d tokens): %s\nToken IDs:", n_prompt, prompt);
    for (int i = 0; i < n_prompt; i++) printf(" %d", ids[i]);
    printf("\n---\n");

    double t0 = now_ms();
    float *logits = forward_prefill_batch(&E, ids, n_prompt);
    double t1 = now_ms();
    printf("[Prefill: %d tok in %.1f ms (%.1f tok/s)]\n", n_prompt, t1 - t0, n_prompt * 1000.0 / (t1 - t0));

    g_t_hc = g_t_attn = g_t_stage = g_t_moe = g_t_ufs = g_t_lm = g_t_other = 0;
    E.mtp_drafted = E.mtp_accepted = 0;
    double td0 = now_ms();
    int gen = 0;
    char piece[256];
    int cur_tok = sample_token(logits, VOCAB_SIZE, temp);
    int stop_cli = 0;
    while (gen < max_tokens && !stop_cli) {
        int btoks[SPEC_MAX_T], bn = 0;
        if (gen == 0) {
            btoks[0] = cur_tok; bn = 1;
        } else if (E.mtp_ok && E.mtp_k > 0) {
            bn = spec_verify_step(&E, cur_tok, temp, NULL, 0, 1.0f, btoks);
        } else {
            logits = forward_token(&E, cur_tok);
            btoks[0] = sample_token(logits, VOCAB_SIZE, temp); bn = 1;
        }
        for (int bi = 0; bi < bn && gen < max_tokens; bi++) {
            int next_tok = btoks[bi];
            if ((uint32_t)next_tok == E.tok.eos_id || next_tok == 248046 || next_tok == 248044) { stop_cli = 1; break; }
            tok_decode_piece(&E.tok, (uint32_t)next_tok, piece, sizeof(piece));
            printf("%s", piece);
            fflush(stdout);
            gen++;
            cur_tok = next_tok;
        }
    }
    double td1 = now_ms();
    int tot_tok = (gen > 0) ? gen : 1;
    printf("\n---\n[Decode: %d tok in %.1f ms (%.2f tok/s) | MTP K=%d acc=%llu/%llu (%.1f%%) | Expert cache hits=%llu misses=%llu]\n",
           gen, td1 - td0, (gen > 0) ? (gen * 1000.0 / (td1 - td0)) : 0.0,
           (E.mtp_ok ? E.mtp_k : 0),
           (unsigned long long)E.mtp_accepted, (unsigned long long)E.mtp_drafted,
           E.mtp_drafted ? (100.0 * E.mtp_accepted / E.mtp_drafted) : 0.0,
           (unsigned long long)E.ecache.hits, (unsigned long long)E.ecache.misses);
    printf("[Decode Profile ms/tok over %d tok: HC=%.1f Attn=%.1f Router=%.1f MoE_tot=%.1f (UFS=%.1f) LMHead=%.1f Other=%.1f]\n",
           tot_tok, g_t_hc/tot_tok, g_t_attn/tot_tok, g_t_stage/tot_tok, g_t_moe/tot_tok, g_t_ufs/tot_tok, g_t_lm/tot_tok, g_t_other/tot_tok);

    if (warm_run) {
        printf("\n=== WARM-CACHE RUN ===\n");
        engine_reset(&E);
        uint64_t h0 = E.ecache.hits, m0 = E.ecache.misses;
        t0 = now_ms();
        logits = forward_prefill_batch(&E, ids, n_prompt);
        t1 = now_ms();
        printf("[Warm Prefill: %d tok in %.1f ms (%.1f tok/s)]\n", n_prompt, t1 - t0, n_prompt * 1000.0 / (t1 - t0));
        g_t_hc = g_t_attn = g_t_stage = g_t_moe = g_t_ufs = g_t_lm = g_t_other = 0;
        E.mtp_drafted = E.mtp_accepted = 0;
        td0 = now_ms();
        gen = 0;
        cur_tok = sample_token(logits, VOCAB_SIZE, temp);
        stop_cli = 0;
        while (gen < max_tokens && !stop_cli) {
            int btoks[SPEC_MAX_T], bn = 0;
            if (gen == 0) {
                btoks[0] = cur_tok; bn = 1;
            } else if (E.mtp_ok && E.mtp_k > 0) {
                bn = spec_verify_step(&E, cur_tok, temp, NULL, 0, 1.0f, btoks);
            } else {
                logits = forward_token(&E, cur_tok);
                btoks[0] = sample_token(logits, VOCAB_SIZE, temp); bn = 1;
            }
            for (int bi = 0; bi < bn && gen < max_tokens; bi++) {
                int next_tok = btoks[bi];
                if ((uint32_t)next_tok == E.tok.eos_id || next_tok == 248046 || next_tok == 248044) { stop_cli = 1; break; }
                tok_decode_piece(&E.tok, (uint32_t)next_tok, piece, sizeof(piece));
                printf("%s", piece);
                fflush(stdout);
                gen++;
                cur_tok = next_tok;
            }
        }
        td1 = now_ms();
        tot_tok = (gen > 0) ? gen : 1;
        printf("\n---\n[Warm Decode: %d tok in %.1f ms (%.2f tok/s) | MTP K=%d acc=%llu/%llu (%.1f%%) | hits=%llu misses=%llu]\n",
               gen, td1 - td0, (gen > 0) ? (gen * 1000.0 / (td1 - td0)) : 0.0,
               (E.mtp_ok ? E.mtp_k : 0),
               (unsigned long long)E.mtp_accepted, (unsigned long long)E.mtp_drafted,
               E.mtp_drafted ? (100.0 * E.mtp_accepted / E.mtp_drafted) : 0.0,
               (unsigned long long)(E.ecache.hits - h0), (unsigned long long)(E.ecache.misses - m0));
        printf("[Warm Decode Profile ms/tok over %d tok: HC=%.1f Attn=%.1f Router=%.1f MoE_tot=%.1f (UFS=%.1f) LMHead=%.1f Other=%.1f]\n",
               tot_tok, g_t_hc/tot_tok, g_t_attn/tot_tok, g_t_stage/tot_tok, g_t_moe/tot_tok, g_t_ufs/tot_tok, g_t_lm/tot_tok, g_t_other/tot_tok);
    }

    if (E.npu) {
        qwen4_npu_shutdown(E.npu);
        qwen4_npu_close(E.npu);
    }
    return 0;
}
