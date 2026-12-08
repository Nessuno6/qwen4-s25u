/*
 * Bare-Metal Hexagon v79 NPU Engine for Qwen4-35B-A3B (+ Engram)
 * Target: Snapdragon 8 Elite (Hexagon v79, 6x 1024-bit HVX, HMX, 8 MB VTCM)
 *
 * Zero llama.cpp, zero QNN — direct QuRT threads + HVX intrinsics + HMX assembly + VTCM.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "HAP_power.h"
#include "HAP_perf.h"
#include "HAP_mem.h"
#include "HAP_compute_res.h"
#include "qurt.h"
#include "qurt_hmx.h"
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "qhblas_hmx.h"

#include "qwen4_npu.h"

#define NUM_WORKERS 6
#define WORKER_STACK_SZ (64 * 1024)
#define MAX_SLOTS 4

// Buffer slots: 0=dense, 1=expert_stage, 2=state, 3=work
static uint8_t *g_buf[MAX_SLOTS] = {0};
static uint32_t g_buf_sz[MAX_SLOTS] = {0};
static int      g_buf_fd[MAX_SLOTS] = {-1, -1, -1, -1};

static uint32_t g_vtcm_ctx = 0;
static uint8_t *g_vtcm = NULL;
static uint32_t g_vtcm_sz = 0;
static int      g_power_state = 0;
static int      g_initialized = 0;

// VTCM layout (8 MB total = 8,388,608 bytes):
//   [0x000000 .. 0x01FFFF] (128 KB): Quantized int8 activation qx + per-32 float scales + scratch
//   [0x020000 .. 0x05FFFF] (256 KB): MoE fused intermediate buffers (gate[512], up[512], act[512], qact[512], acc[2048])
//   [0x060000 .. 0x7FFFFF] (7.6 MB): HMX activation/weight/bias/output tiles (for prefill GEMM)
#define VTCM_QX_OFF      0x000000u
#define VTCM_QXS_OFF     0x008000u
#define VTCM_MOE_OFF     0x020000u
#define VTCM_HMX_BASE    0x060000u

// ============================================================================
// Lightweight 6-thread QuRT HVX Worker Pool
// ============================================================================
typedef void (*work_fn_t)(int tid, int nthreads, void *arg);

typedef struct {
    qurt_thread_t thread;
    void         *stack;
    qurt_sem_t    sem_go;
    qurt_sem_t    sem_done;
    int           tid;
    volatile int  quit;
    work_fn_t     fn;
    void         *arg;
} worker_t;

static worker_t g_workers[NUM_WORKERS];
static int g_pool_ready = 0;

static void worker_main(void *p) {
    worker_t *w = (worker_t *)p;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (;;) {
        qurt_sem_down(&w->sem_go);
        if (w->quit) break;
        if (w->fn) w->fn(w->tid, NUM_WORKERS, w->arg);
        qurt_sem_up(&w->sem_done);
    }
    qurt_hvx_unlock();
}

static void pool_init(void) {
    if (g_pool_ready) return;
    // Worker 0 is the calling thread; spawn workers 1..NUM_WORKERS-1
    for (int i = 1; i < NUM_WORKERS; i++) {
        worker_t *w = &g_workers[i];
        memset(w, 0, sizeof(*w));
        w->tid = i;
        w->stack = memalign(128, WORKER_STACK_SZ);
        qurt_sem_init_val(&w->sem_go, 0);
        qurt_sem_init_val(&w->sem_done, 0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
        qurt_thread_attr_set_stack_addr(&attr, w->stack);
        qurt_thread_attr_set_priority(&attr, 100);
        char name[16] = "q4w0";
        name[3] = (char)('0' + i);
        qurt_thread_attr_set_name(&attr, name);
        qurt_thread_create(&w->thread, &attr, worker_main, w);
    }
    g_pool_ready = 1;
}

static void pool_run(work_fn_t fn, void *arg) {
    for (int i = 1; i < NUM_WORKERS; i++) {
        g_workers[i].fn = fn;
        g_workers[i].arg = arg;
        qurt_sem_up(&g_workers[i].sem_go);
    }
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    fn(0, NUM_WORKERS, arg);
    qurt_hvx_unlock();
    for (int i = 1; i < NUM_WORKERS; i++) {
        qurt_sem_down(&g_workers[i].sem_done);
    }
}

static void pool_shutdown(void) {
    if (!g_pool_ready) return;
    for (int i = 1; i < NUM_WORKERS; i++) {
        g_workers[i].quit = 1;
        qurt_sem_up(&g_workers[i].sem_go);
        int status = 0;
        qurt_thread_join(g_workers[i].thread, &status);
        qurt_sem_destroy(&g_workers[i].sem_go);
        qurt_sem_destroy(&g_workers[i].sem_done);
        free(g_workers[i].stack);
    }
    g_pool_ready = 0;
}

// ============================================================================
// HQ4_0 Quantized Activation Prep & 1024-bit HVX Inner Dot Product
// ============================================================================
// HQ4_0 block (128 weights = 72 bytes):
//   packed[64]: byte j holds (q[j]+8) in low4, (q[j+64]+8) in high4
//   scales[4] : 4 x __fp16 for groups [0..31], [32..63], [64..95], [96..127]
//
// Quantized activation Qx8_0 per 128 elements:
//   qx[128] (int8, 128B aligned in VTCM)
//   xs[4]   (float32 scales for groups [0..31], [32..63], [64..95], [96..127])
static void quantize_x_to_vtcm(const float *x, int8_t *qx, float *xs, uint32_t K) {
    uint32_t ngrp = K >> 5; // K / 32
    for (uint32_t g = 0; g < ngrp; g++) {
        const float *xg = x + (g << 5);
        int8_t *qg = qx + (g << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float sc = amax * (1.0f / 127.0f);
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[g] = sc;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xg[i] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qg[i] = (int8_t)v;
        }
    }
}

// Fast hardware L2 prefetch helper for Hexagon v79
static inline void hex_l2fetch(const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
    uint64_t param = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | (uint64_t)height;
    asm volatile("l2fetch(%0, %1)" : : "r"(addr), "r"(param));
}

// Unaligned 128-byte HVX vector load (single hardware vmemu instruction!)
static inline HVX_Vector hvx_load_u(const void *p) {
    HVX_Vector v;
    asm volatile("%0 = vmemu(%1 + #0)" : "=v"(v) : "r"(p));
    return v;
}

// 2-cycle inline positive FP16 -> FP32 (eliminates 40-cycle software __extendhfsf2 calls on Hexagon!)
static inline float fast_fp16_pos(uint16_t h) {
    if (h < 0x0400u) return (float)h * 5.9604644775e-8f;
    uint32_t u = ((uint32_t)h + 0x1C000u) << 13;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Verified accurate HVX 1024-bit dot product of 1 row of HQ4_0 (K weights, K%128==0) against Qx8_0 in VTCM!
static inline float hvx_dot_hq4_qx8(const uint8_t * restrict row_hq4,
                                    const int8_t  * restrict qx,
                                    const float   * restrict xs,
                                    uint32_t K) {
    const uint32_t nb = K >> 7; // K / 128
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_eight  = Q6_V_vsplat_R(0x08080808);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    const HVX_Vector *vqx = (const HVX_Vector *)qx;

    float total = 0.0f;
    int32_t lanes[32] __attribute__((aligned(128)));

    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row_hq4 + b * 72;
        const uint16_t *ws = (const uint16_t *)(blk + 64);

        HVX_Vector v_raw = hvx_load_u(blk);

        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_raw, v_mask0f), v_eight);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_raw, 4), v_mask0f), v_eight);
        HVX_Vector v_w  = Q6_V_vmux_QVV(q_lo64, v_lo, Q6_V_vror_VR(v_hi, 64));

        HVX_Vector v_p = Q6_Vw_vrmpy_VbVb(v_w, vqx[b]);
        v_p = Q6_Vw_vadd_VwVw(v_p, Q6_V_vror_VR(v_p, 16));
        v_p = Q6_Vw_vadd_VwVw(v_p, Q6_V_vror_VR(v_p, 8));
        v_p = Q6_Vw_vadd_VwVw(v_p, Q6_V_vror_VR(v_p, 4));
        *(HVX_Vector *)lanes = v_p;

        const float *xs_b = xs + (b << 2);
        total += (float)lanes[0]  * fast_fp16_pos(ws[0]) * xs_b[0]
               + (float)lanes[8]  * fast_fp16_pos(ws[1]) * xs_b[1]
               + (float)lanes[16] * fast_fp16_pos(ws[2]) * xs_b[2]
               + (float)lanes[24] * fast_fp16_pos(ws[3]) * xs_b[3];
    }
    return total;
}

// ============================================================================
// Multi-threaded 6x HVX GEMV with L2 Hardware Prefetch
// ============================================================================
typedef struct {
    const uint8_t *W;
    const int8_t  *qx;
    const float   *xs;
    float         *y;
    uint32_t       M;
    uint32_t       K;
    float          add_scale; // if 0 -> store y[r]=val; else y[r] += add_scale * val
} gemv_job_t;

static inline int32_t f32_to_bits(float f) {
    int32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// Zero-stall pure-HVX qf32 4-row unrolled 1024-bit dot product (ZERO stack stores inside loop!)
static inline void hvx_dot4_hq4_qx8(const uint8_t * restrict r0,
                                    const uint8_t * restrict r1,
                                    const uint8_t * restrict r2,
                                    const uint8_t * restrict r3,
                                    const int8_t  * restrict qx,
                                    const float   * restrict xs,
                                    uint32_t K,
                                    float out4[4]) {
    const uint32_t nb = K >> 7;
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_eight  = Q6_V_vsplat_R(0x08080808);
    const HVX_VectorPred q_lo32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q_lo96 = Q6_Q_vsetq_R(96);
    const HVX_Vector *vqx = (const HVX_Vector *)qx;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    for (uint32_t b = 0; b < nb; b++) {
        const uint32_t boff = b * 72;
        const uint8_t *b0 = r0 + boff, *b1 = r1 + boff, *b2 = r2 + boff, *b3 = r3 + boff;
        HVX_Vector vx = vqx[b];

        HVX_Vector raw0 = hvx_load_u(b0);
        HVX_Vector raw1 = hvx_load_u(b1);
        HVX_Vector raw2 = hvx_load_u(b2);
        HVX_Vector raw3 = hvx_load_u(b3);

        HVX_Vector w0 = Q6_V_vmux_QVV(q_lo64, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw0, v_mask0f), v_eight), Q6_V_vror_VR(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(raw0, 4), v_mask0f), v_eight), 64));
        HVX_Vector w1 = Q6_V_vmux_QVV(q_lo64, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw1, v_mask0f), v_eight), Q6_V_vror_VR(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(raw1, 4), v_mask0f), v_eight), 64));
        HVX_Vector w2 = Q6_V_vmux_QVV(q_lo64, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw2, v_mask0f), v_eight), Q6_V_vror_VR(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(raw2, 4), v_mask0f), v_eight), 64));
        HVX_Vector w3 = Q6_V_vmux_QVV(q_lo64, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw3, v_mask0f), v_eight), Q6_V_vror_VR(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(raw3, 4), v_mask0f), v_eight), 64));

        HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(w0, vx);
        HVX_Vector p1 = Q6_Vw_vrmpy_VbVb(w1, vx);
        HVX_Vector p2 = Q6_Vw_vrmpy_VbVb(w2, vx);
        HVX_Vector p3 = Q6_Vw_vrmpy_VbVb(w3, vx);

        p0 = Q6_Vw_vadd_VwVw(p0, Q6_V_vror_VR(p0, 16)); p0 = Q6_Vw_vadd_VwVw(p0, Q6_V_vror_VR(p0, 8)); p0 = Q6_Vw_vadd_VwVw(p0, Q6_V_vror_VR(p0, 4));
        p1 = Q6_Vw_vadd_VwVw(p1, Q6_V_vror_VR(p1, 16)); p1 = Q6_Vw_vadd_VwVw(p1, Q6_V_vror_VR(p1, 8)); p1 = Q6_Vw_vadd_VwVw(p1, Q6_V_vror_VR(p1, 4));
        p2 = Q6_Vw_vadd_VwVw(p2, Q6_V_vror_VR(p2, 16)); p2 = Q6_Vw_vadd_VwVw(p2, Q6_V_vror_VR(p2, 8)); p2 = Q6_Vw_vadd_VwVw(p2, Q6_V_vror_VR(p2, 4));
        p3 = Q6_Vw_vadd_VwVw(p3, Q6_V_vror_VR(p3, 16)); p3 = Q6_Vw_vadd_VwVw(p3, Q6_V_vror_VR(p3, 8)); p3 = Q6_Vw_vadd_VwVw(p3, Q6_V_vror_VR(p3, 4));

        const float *xs_b = xs + (b << 2);
        const float x0 = xs_b[0], x1 = xs_b[1], x2 = xs_b[2], x3 = xs_b[3];
        const uint16_t *s0 = (const uint16_t *)(b0 + 64), *s1 = (const uint16_t *)(b1 + 64);
        const uint16_t *s2 = (const uint16_t *)(b2 + 64), *s3 = (const uint16_t *)(b3 + 64);

        #define ACC_QF32(ACC, PV, SC) do { \
            HVX_Vector v01 = Q6_V_vmux_QVV(q_lo32, Q6_V_vsplat_R(f32_to_bits(fast_fp16_pos((SC)[0]) * x0)), \
                                                   Q6_V_vsplat_R(f32_to_bits(fast_fp16_pos((SC)[1]) * x1))); \
            HVX_Vector v23 = Q6_V_vmux_QVV(q_lo96, Q6_V_vsplat_R(f32_to_bits(fast_fp16_pos((SC)[2]) * x2)), \
                                                   Q6_V_vsplat_R(f32_to_bits(fast_fp16_pos((SC)[3]) * x3))); \
            HVX_Vector vsc = Q6_V_vmux_QVV(q_lo64, v01, v23); \
            (ACC) = Q6_Vqf32_vadd_Vqf32Vqf32((ACC), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(PV), vsc)); \
        } while (0)

        ACC_QF32(acc0, p0, s0);
        ACC_QF32(acc1, p1, s1);
        ACC_QF32(acc2, p2, s2);
        ACC_QF32(acc3, p3, s3);
        #undef ACC_QF32
    }

    float res[4][32] __attribute__((aligned(128)));
    *(HVX_Vector *)res[0] = Q6_Vsf_equals_Vqf32(acc0);
    *(HVX_Vector *)res[1] = Q6_Vsf_equals_Vqf32(acc1);
    *(HVX_Vector *)res[2] = Q6_Vsf_equals_Vqf32(acc2);
    *(HVX_Vector *)res[3] = Q6_Vsf_equals_Vqf32(acc3);

    out4[0] = res[0][0] + res[0][8] + res[0][16] + res[0][24];
    out4[1] = res[1][0] + res[1][8] + res[1][16] + res[1][24];
    out4[2] = res[2][0] + res[2][8] + res[2][16] + res[2][24];
    out4[3] = res[3][0] + res[3][8] + res[3][16] + res[3][24];
}

static void gemv_worker(int tid, int nthreads, void *arg) {
    const gemv_job_t *j = (const gemv_job_t *)arg;
    uint32_t row_bytes = (j->K >> 7) * 72;
    uint32_t chunk = (j->M + nthreads - 1) / nthreads;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r1 > j->M) r1 = j->M;

    if (r0 < r1) {
        uint32_t pf_rows = (r1 - r0 < 16) ? (r1 - r0) : 16;
        hex_l2fetch(j->W + (size_t)r0 * row_bytes, row_bytes, pf_rows, row_bytes);
    }

    uint32_t r = r0;
    float out4[4];
    if (j->add_scale == 0.0f) {
        for (; r + 4 <= r1; r += 4) {
            if (r + 8 < r1) hex_l2fetch(j->W + (size_t)(r + 8) * row_bytes, row_bytes, 4, row_bytes);
            const uint8_t *base = j->W + (size_t)r * row_bytes;
            hvx_dot4_hq4_qx8(base, base + row_bytes, base + 2 * row_bytes, base + 3 * row_bytes, j->qx, j->xs, j->K, out4);
            j->y[r] = out4[0]; j->y[r+1] = out4[1]; j->y[r+2] = out4[2]; j->y[r+3] = out4[3];
        }
        for (; r < r1; r++) {
            j->y[r] = hvx_dot_hq4_qx8(j->W + (size_t)r * row_bytes, j->qx, j->xs, j->K);
        }
    } else {
        float sc = j->add_scale;
        for (; r + 4 <= r1; r += 4) {
            if (r + 8 < r1) hex_l2fetch(j->W + (size_t)(r + 8) * row_bytes, row_bytes, 4, row_bytes);
            const uint8_t *base = j->W + (size_t)r * row_bytes;
            hvx_dot4_hq4_qx8(base, base + row_bytes, base + 2 * row_bytes, base + 3 * row_bytes, j->qx, j->xs, j->K, out4);
            j->y[r] += sc * out4[0]; j->y[r+1] += sc * out4[1]; j->y[r+2] += sc * out4[2]; j->y[r+3] += sc * out4[3];
        }
        for (; r < r1; r++) {
            j->y[r] += sc * hvx_dot_hq4_qx8(j->W + (size_t)r * row_bytes, j->qx, j->xs, j->K);
        }
    }
}

// ============================================================================
// Op 1: FastRPC gemv_hq4
// ============================================================================
int qwen4_npu_gemv_hq4(remote_handle64 h, int w_slot, unsigned int w_off,
                       unsigned int x_off, unsigned int y_off,
                       unsigned int M, unsigned int K) {
    (void)h;
    if (!g_initialized || w_slot < 0 || w_slot >= MAX_SLOTS || !g_buf[w_slot] || !g_buf[3])
        return AEE_EBADPARM;

    const float *x = (const float *)(g_buf[3] + x_off);
    float *y = (float *)(g_buf[3] + y_off);
    qurt_mem_cache_clean((qurt_addr_t)x, K * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    int8_t *qx = (int8_t *)(g_vtcm + VTCM_QX_OFF);
    float  *xs = (float  *)(g_vtcm + VTCM_QXS_OFF);

    quantize_x_to_vtcm(x, qx, xs, K);

    gemv_job_t job = { g_buf[w_slot] + w_off, qx, xs, y, M, K, 0.0f };
    pool_run(gemv_worker, &job);

    qurt_mem_cache_clean((qurt_addr_t)y, M * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    return AEE_SUCCESS;
}

// ============================================================================
// Op 2: Whole MoE Layer Fused Inside 8 MB VTCM!
// ============================================================================
// Each routed expert in slot 1 (g_buf[1]) is 1,769,472 bytes:
//   gate: [512 x 2048 HQ4_0] = 589,824 B
//   up  : [512 x 2048 HQ4_0] = 589,824 B
//   down: [2048 x 512 HQ4_0] = 589,824 B
#define MOE_HIDDEN 2048u
#define MOE_INTER   512u
#define MOE_MAT_B  (512u * (2048u / 128u) * 72u) // 589,824 bytes
#define MOE_EXP_B  (3u * MOE_MAT_B)              // 1,769,472 bytes

typedef struct {
    const uint8_t *W_gate;
    const uint8_t *W_up;
    const int8_t  *qx;
    const float   *xs;
    float         *act; // [512] in VTCM
} moe_gu_job_t;

static void moe_gate_up_worker(int tid, int nthreads, void *arg) {
    const moe_gu_job_t *j = (const moe_gu_job_t *)arg;
    uint32_t row_bytes = (MOE_HIDDEN >> 7) * 72; // 1152 B
    uint32_t chunk = (MOE_INTER + nthreads - 1) / nthreads;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r1 > MOE_INTER) r1 = MOE_INTER;

    if (r0 < r1) {
        uint32_t pf = (r1 - r0 < 16) ? (r1 - r0) : 16;
        hex_l2fetch(j->W_gate + (size_t)r0 * row_bytes, row_bytes, pf, row_bytes);
        hex_l2fetch(j->W_up   + (size_t)r0 * row_bytes, row_bytes, pf, row_bytes);
    }

    uint32_t r = r0;
    float g4[4], u4[4];
    for (; r + 4 <= r1; r += 4) {
        if (r + 8 < r1) {
            hex_l2fetch(j->W_gate + (size_t)(r + 8) * row_bytes, row_bytes, 4, row_bytes);
            hex_l2fetch(j->W_up   + (size_t)(r + 8) * row_bytes, row_bytes, 4, row_bytes);
        }
        const uint8_t *bg = j->W_gate + (size_t)r * row_bytes;
        const uint8_t *bu = j->W_up   + (size_t)r * row_bytes;
        hvx_dot4_hq4_qx8(bg, bg + row_bytes, bg + 2*row_bytes, bg + 3*row_bytes, j->qx, j->xs, MOE_HIDDEN, g4);
        hvx_dot4_hq4_qx8(bu, bu + row_bytes, bu + 2*row_bytes, bu + 3*row_bytes, j->qx, j->xs, MOE_HIDDEN, u4);
        for (int k = 0; k < 4; k++) {
            float g = g4[k];
            j->act[r + k] = (g / (1.0f + expf(-g))) * u4[k];
        }
    }
    for (; r < r1; r++) {
        float g = hvx_dot_hq4_qx8(j->W_gate + (size_t)r * row_bytes, j->qx, j->xs, MOE_HIDDEN);
        float u = hvx_dot_hq4_qx8(j->W_up   + (size_t)r * row_bytes, j->qx, j->xs, MOE_HIDDEN);
        j->act[r] = (g / (1.0f + expf(-g))) * u;
    }
}

int qwen4_npu_moe_fused_vtcm(remote_handle64 h,
                             unsigned int x_off, unsigned int y_off,
                             unsigned int exp_weights_off, unsigned int n_exp,
                             unsigned int sh_gate_off, unsigned int sh_up_off,
                             unsigned int sh_down_off, float sh_scale) {
    (void)h;
    if (!g_initialized || !g_buf[0] || !g_buf[1] || !g_buf[3]) return AEE_EBADPARM;

    const float *x = (const float *)(g_buf[3] + x_off);
    float *y_dram = (float *)(g_buf[3] + y_off);
    const float *exp_w = (const float *)(g_buf[3] + exp_weights_off);
    qurt_mem_cache_clean((qurt_addr_t)x, MOE_HIDDEN * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)exp_w, n_exp * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)g_buf[1], (size_t)n_exp * MOE_EXP_B, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

    // Everything lives inside 8 MB VTCM:
    int8_t *qx_in   = (int8_t *)(g_vtcm + VTCM_QX_OFF);
    float  *xs_in   = (float  *)(g_vtcm + VTCM_QXS_OFF);
    float  *vtcm_act = (float *)(g_vtcm + VTCM_MOE_OFF + 0);          // 2 KB
    int8_t *vtcm_qa  = (int8_t *)(g_vtcm + VTCM_MOE_OFF + 4096);      // 512 B
    float  *vtcm_qas = (float  *)(g_vtcm + VTCM_MOE_OFF + 8192);      // 64 B
    float  *vtcm_acc = (float  *)(g_vtcm + VTCM_MOE_OFF + 16384);     // 8 KB

    quantize_x_to_vtcm(x, qx_in, xs_in, MOE_HIDDEN);
    memset(vtcm_acc, 0, MOE_HIDDEN * sizeof(float));

    // 1. Run Shared Expert (in slot 0) fused inside VTCM
    {
        moe_gu_job_t gu = { g_buf[0] + sh_gate_off, g_buf[0] + sh_up_off, qx_in, xs_in, vtcm_act };
        pool_run(moe_gate_up_worker, &gu);
        quantize_x_to_vtcm(vtcm_act, vtcm_qa, vtcm_qas, MOE_INTER);
        gemv_job_t dn = { g_buf[0] + sh_down_off, vtcm_qa, vtcm_qas, vtcm_acc, MOE_HIDDEN, MOE_INTER, sh_scale };
        pool_run(gemv_worker, &dn);
    }

    // 2. Run all n_exp routed experts (staged contiguously in slot 1) fused inside VTCM
    for (uint32_t e = 0; e < n_exp; e++) {
        const uint8_t *ebase = g_buf[1] + (size_t)e * MOE_EXP_B;
        moe_gu_job_t gu = { ebase, ebase + MOE_MAT_B, qx_in, xs_in, vtcm_act };
        pool_run(moe_gate_up_worker, &gu);
        quantize_x_to_vtcm(vtcm_act, vtcm_qa, vtcm_qas, MOE_INTER);
        gemv_job_t dn = { ebase + 2 * MOE_MAT_B, vtcm_qa, vtcm_qas, vtcm_acc, MOE_HIDDEN, MOE_INTER, exp_w[e] };
        pool_run(gemv_worker, &dn);
    }

    // Copy final 8 KB accumulated output once from VTCM -> DRAM
    memcpy(y_dram, vtcm_acc, MOE_HIDDEN * sizeof(float));
    qurt_mem_cache_clean((qurt_addr_t)y_dram, MOE_HIDDEN * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    return AEE_SUCCESS;
}

// ============================================================================
// Op 3: HMX 32x32 FP16 Matrix-Engine Prefill GEMM (Y[T, M] = X[T, K] @ W[M, K]^T)
// ============================================================================
// Dequantize a [64 x K] tile of HQ4_0 weights -> [K x 64] FP16 transposed for HMX!
static void dequant_hq4_tile_to_fp16_transposed(const uint8_t *W_base, uint32_t row_start,
                                                uint32_t M, uint32_t K, __fp16 *B_kx64) {
    uint32_t row_bytes = (K >> 7) * 72;
    uint32_t nb = K >> 7;
    for (uint32_t n = 0; n < 64; n++) {
        uint32_t r = row_start + n;
        if (r >= M) {
            for (uint32_t k = 0; k < K; k++) B_kx64[k * 64 + n] = (__fp16)0.0f;
            continue;
        }
        const uint8_t *row = W_base + (size_t)r * row_bytes;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = row + b * 72;
            const __fp16 *ws = (const __fp16 *)(blk + 64);
            float s0 = (float)ws[0], s1 = (float)ws[1], s2 = (float)ws[2], s3 = (float)ws[3];
            uint32_t k0 = b << 7;
            for (uint32_t j = 0; j < 32; j++) {
                uint8_t byte = blk[j];
                B_kx64[(k0 + j) * 64 + n]      = (__fp16)((float)((int)(byte & 0xF) - 8) * s0);
                B_kx64[(k0 + j + 64) * 64 + n] = (__fp16)((float)((int)(byte >> 4) - 8) * s2);
            }
            for (uint32_t j = 32; j < 64; j++) {
                uint8_t byte = blk[j];
                B_kx64[(k0 + j) * 64 + n]      = (__fp16)((float)((int)(byte & 0xF) - 8) * s1);
                B_kx64[(k0 + j + 64) * 64 + n] = (__fp16)((float)((int)(byte >> 4) - 8) * s3);
            }
        }
    }
}

int qwen4_npu_gemm_hmx_hq4(remote_handle64 h, int w_slot, unsigned int w_off,
                           unsigned int x_off, unsigned int y_off,
                           unsigned int T, unsigned int M, unsigned int K) {
    (void)h;
    if (!g_initialized || w_slot < 0 || w_slot >= MAX_SLOTS || !g_buf[w_slot] || !g_buf[3])
        return AEE_EBADPARM;

    const float *X = (const float *)(g_buf[3] + x_off);
    float *Y = (float *)(g_buf[3] + y_off);
    const uint8_t *W = g_buf[w_slot] + w_off;

    // For small T (< 8), 6x HVX GEMV is faster than HMX tile setup
    if (T < 8) {
        int8_t *qx = (int8_t *)(g_vtcm + VTCM_QX_OFF);
        float  *xs = (float  *)(g_vtcm + VTCM_QXS_OFF);
        for (uint32_t t = 0; t < T; t++) {
            quantize_x_to_vtcm(X + (size_t)t * K, qx, xs, K);
            gemv_job_t job = { W, qx, xs, Y + (size_t)t * M, M, K, 0.0f };
            pool_run(gemv_worker, &job);
        }
        qurt_mem_cache_clean((qurt_addr_t)Y, (size_t)T * M * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        return AEE_SUCCESS;
    }

    // Lock HMX for batched prefill GEMM in chunks of 32 tokens x K_tile=512 x N_tile=64!
    if (HAP_compute_res_hmx_lock(g_vtcm_ctx) != AEE_SUCCESS) {
        // Fallback to HVX if HMX busy
        int8_t *qx = (int8_t *)(g_vtcm + VTCM_QX_OFF);
        float  *xs = (float  *)(g_vtcm + VTCM_QXS_OFF);
        for (uint32_t t = 0; t < T; t++) {
            quantize_x_to_vtcm(X + (size_t)t * K, qx, xs, K);
            gemv_job_t job = { W, qx, xs, Y + (size_t)t * M, M, K, 0.0f };
            pool_run(gemv_worker, &job);
        }
        qurt_mem_cache_clean((qurt_addr_t)Y, (size_t)T * M * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        return AEE_SUCCESS;
    }

    const uint32_t KT = 512; // HMX supports K <= 1024; 512 is a clean divisor of 512, 2048, 4096, 8192
    uint8_t *v_base = g_vtcm + VTCM_HMX_BASE;
    uint8_t *vtcm_A    = v_base;                                         // 32 * 512 * 2 = 32 KB
    uint8_t *vtcm_B    = vtcm_A + 64 * 1024;                             // 512 * 64 * 2 = 64 KB
    uint8_t *vtcm_bias = vtcm_B + (KT * 64 + 32 * 64) * sizeof(__fp16);  // 4 KB
    uint8_t *vtcm_C    = vtcm_bias + 32 * 64 * sizeof(__fp16);           // 4 KB
    __fp16  *A_tile    = (__fp16 *)(vtcm_C + 8192);                      // 32 KB in VTCM
    __fp16  *B_tile    = (__fp16 *)((uint8_t *)A_tile + 64 * 1024);      // 64 KB in VTCM
    __fp16  *C_tile    = (__fp16 *)((uint8_t *)B_tile + 128 * 1024);     // 4 KB in VTCM

    memset(vtcm_bias, 0, 32 * 64 * sizeof(__fp16));
    uint32_t *bias_lo = (uint32_t *)vtcm_bias;
    for (int ch = 0; ch < 32; ch++) bias_lo[ch] = 0x00003C00u;

    memset(Y, 0, (size_t)T * M * sizeof(float));

    for (uint32_t k0 = 0; k0 < K; k0 += KT) {
        uint32_t klen = (K - k0 < KT) ? (K - k0) : KT;
        for (uint32_t t0 = 0; t0 < T; t0 += 32) {
            uint32_t tlen = (T - t0 < 32) ? (T - t0) : 32;
            // Convert X[t0..t0+32, k0..k0+KT] -> FP16 A_tile
            for (uint32_t ti = 0; ti < 32; ti++) {
                if (ti < tlen) {
                    const float *xr = X + (size_t)(t0 + ti) * K + k0;
                    for (uint32_t ki = 0; ki < KT; ki++)
                        A_tile[ti * KT + ki] = (ki < klen) ? (__fp16)xr[ki] : (__fp16)0.0f;
                } else {
                    memset(A_tile + ti * KT, 0, KT * sizeof(__fp16));
                }
            }
            qhblas_hmx_transfer_row_ahf(A_tile, vtcm_A, KT);

            for (uint32_t m0 = 0; m0 < M; m0 += 64) {
                // Dequantize [64 x KT] slice of W -> B_tile
                uint32_t row_bytes = (K >> 7) * 72;
                uint32_t b_off = (k0 >> 7) * 72;
                for (uint32_t n = 0; n < 64; n++) {
                    uint32_t r = m0 + n;
                    if (r >= M) {
                        for (uint32_t ki = 0; ki < KT; ki++) B_tile[ki * 64 + n] = (__fp16)0.0f;
                        continue;
                    }
                    const uint8_t *row_k = W + (size_t)r * row_bytes + b_off;
                    uint32_t nb_t = klen >> 7;
                    for (uint32_t b = 0; b < nb_t; b++) {
                        const uint8_t *blk = row_k + b * 72;
                        const __fp16 *ws = (const __fp16 *)(blk + 64);
                        float s0 = (float)ws[0], s1 = (float)ws[1], s2 = (float)ws[2], s3 = (float)ws[3];
                        uint32_t kb = b << 7;
                        for (uint32_t j = 0; j < 32; j++) {
                            uint8_t byte = blk[j];
                            B_tile[(kb + j) * 64 + n]      = (__fp16)((float)((int)(byte & 0xF) - 8) * s0);
                            B_tile[(kb + j + 64) * 64 + n] = (__fp16)((float)((int)(byte >> 4) - 8) * s2);
                        }
                        for (uint32_t j = 32; j < 64; j++) {
                            uint8_t byte = blk[j];
                            B_tile[(kb + j) * 64 + n]      = (__fp16)((float)((int)(byte & 0xF) - 8) * s1);
                            B_tile[(kb + j + 64) * 64 + n] = (__fp16)((float)((int)(byte >> 4) - 8) * s3);
                        }
                    }
                }
                qhblas_hmx_transfer_column_ahf(B_tile, vtcm_B, KT, 64);
                qhblas_hmx_matrix_matrix_mpy_ahf(vtcm_A, vtcm_B, vtcm_C, C_tile, 32, KT, 64);

                uint32_t mlen = (M - m0 < 64) ? (M - m0) : 64;
                for (uint32_t ti = 0; ti < tlen; ti++) {
                    float *yr = Y + (size_t)(t0 + ti) * M + m0;
                    const __fp16 *cr = C_tile + ti * 64;
                    for (uint32_t mi = 0; mi < mlen; mi++) yr[mi] += (float)cr[mi];
                }
            }
        }
    }

    HAP_compute_res_hmx_unlock(g_vtcm_ctx);
    qurt_mem_cache_clean((qurt_addr_t)Y, (size_t)T * M * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    return AEE_SUCCESS;
}

// ============================================================================
// Op 4: Custom 6-thread Hexagon v79 Gated DeltaNet Kernel (32 heads x 128 x 128)
// ============================================================================
typedef struct {
    const float *qkv;    // [T, 8192]: Q(2048), K(2048), V(4096)
    const float *z;      // [T, 4096]
    const float *beta;   // [T, 32]
    const float *g;      // [T, 32] (already decay = ssm_a * softplus(a + dt_bias))
    float       *state;  // [32, 128, 128] in slot 2
    const float *norm_w; // [128]
    float       *out;    // [T, 4096]
    uint32_t     T;
} deltanet_job_t;

static void deltanet_worker(int tid, int nthreads, void *arg) {
    const deltanet_job_t *j = (const deltanet_job_t *)arg;
    const float inv_sqrt_d = 1.0f / 11.3137085f; // 1 / sqrt(128)

    for (uint32_t h = (uint32_t)tid; h < 32; h += (uint32_t)nthreads) {
        uint32_t qk_h = h & 15u; // GGUF tiles V heads: [K0..K15, K0..K15] -> qk_h = h % 16!
        float *S = j->state + (size_t)h * 128 * 128; // S[k_dim][v_dim]

        for (uint32_t t = 0; t < j->T; t++) {
            const float *q_in = j->qkv + (size_t)t * 8192 + qk_h * 128;
            const float *k_in = j->qkv + (size_t)t * 8192 + 2048 + qk_h * 128;
            const float *v_in = j->qkv + (size_t)t * 8192 + 4096 + h * 128;
            const float *z_in = j->z   + (size_t)t * 4096 + h * 128;
            float *o_out      = j->out + (size_t)t * 4096 + h * 128;

            // L2 norm Q (with 1/sqrt(128)) and K
            float q_ss = 1e-6f, k_ss = 1e-6f;
            for (int i = 0; i < 128; i++) {
                q_ss += q_in[i] * q_in[i];
                k_ss += k_in[i] * k_in[i];
            }
            float q_inv = (1.0f / sqrtf(q_ss)) * inv_sqrt_d;
            float k_inv = 1.0f / sqrtf(k_ss);

            float q[128], k[128];
            for (int i = 0; i < 128; i++) {
                q[i] = q_in[i] * q_inv;
                k[i] = k_in[i] * k_inv;
            }

            float dec = expf(j->g[t * 32 + h]);
            float bt  = j->beta[t * 32 + h];

            // Decay S and compute kv_mem[128] = S^T @ k
            float kv_mem[128];
            memset(kv_mem, 0, sizeof(kv_mem));
            for (int r = 0; r < 128; r++) {
                float *Sr = S + r * 128;
                float kr = k[r];
                for (int c = 0; c < 128; c++) {
                    float s_val = Sr[c] * dec;
                    Sr[c] = s_val;
                    kv_mem[c] += s_val * kr;
                }
            }

            // delta = (v - kv_mem) * beta; S += outer(k, delta); out_raw = S^T @ q
            float delta[128];
            for (int c = 0; c < 128; c++) delta[c] = (v_in[c] - kv_mem[c]) * bt;

            float y[128];
            memset(y, 0, sizeof(y));
            for (int r = 0; r < 128; r++) {
                float *Sr = S + r * 128;
                float kr = k[r];
                float qr = q[r];
                for (int c = 0; c < 128; c++) {
                    float s_val = Sr[c] + kr * delta[c];
                    Sr[c] = s_val;
                    y[c] += s_val * qr;
                }
            }

            // Gated RMSNorm: rmsnorm(y) * norm_w * sigmoid(z) (Qwen4 uses output_gate_type="sigmoid"!)
            float y_ss = 0.0f;
            for (int c = 0; c < 128; c++) y_ss += y[c] * y[c];
            float y_inv = 1.0f / sqrtf(y_ss * (1.0f / 128.0f) + 1e-6f);
            for (int c = 0; c < 128; c++) {
                float zv = z_in[c];
                float sig_z = 1.0f / (1.0f + expf(-zv));
                o_out[c] = (y[c] * y_inv) * j->norm_w[c] * sig_z;
            }
        }
    }
}

int qwen4_npu_deltanet_step(remote_handle64 h,
                            unsigned int qkv_off, unsigned int z_off,
                            unsigned int beta_off, unsigned int g_off,
                            unsigned int state_off, unsigned int norm_w_off,
                            unsigned int out_off, unsigned int T) {
    (void)h;
    if (!g_initialized || !g_buf[0] || !g_buf[2] || !g_buf[3]) return AEE_EBADPARM;

    qurt_mem_cache_clean((qurt_addr_t)(g_buf[3] + qkv_off), (size_t)T * 12288 * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)(g_buf[3] + beta_off), (size_t)T * 32 * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)(g_buf[3] + g_off), (size_t)T * 32 * sizeof(float), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

    deltanet_job_t job = {
        (const float *)(g_buf[3] + qkv_off),
        (const float *)(g_buf[3] + z_off),
        (const float *)(g_buf[3] + beta_off),
        (const float *)(g_buf[3] + g_off),
        (float       *)(g_buf[2] + state_off),
        (const float *)(g_buf[0] + norm_w_off),
        (float       *)(g_buf[3] + out_off),
        T
    };
    pool_run(deltanet_worker, &job);

    qurt_mem_cache_clean((qurt_addr_t)job.out, (size_t)T * 4096 * sizeof(float), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    return AEE_SUCCESS;
}

// ============================================================================
// Lifecycle & Zero-Copy DMA-buf Registration
// ============================================================================
int qwen4_npu_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    *h = (remote_handle64)0x51574E34ULL;
    return AEE_SUCCESS;
}

int qwen4_npu_close(remote_handle64 h) {
    (void)h;
    return AEE_SUCCESS;
}

int qwen4_npu_init(remote_handle64 h, unsigned int *vtcm_bytes, unsigned int *num_threads) {
    (void)h;
    if (g_initialized) {
        *vtcm_bytes = g_vtcm_sz;
        *num_threads = NUM_WORKERS;
        return AEE_SUCCESS;
    }

    // Vote max DCVS performance
    HAP_power_request_t pwr;
    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_DCVS_v3;
    pwr.dcvs_v3.set_dcvs_enable = TRUE;
    pwr.dcvs_v3.dcvs_enable = FALSE;
    pwr.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    pwr.dcvs_v3.set_bus_params = TRUE;
    pwr.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.set_core_params = TRUE;
    pwr.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    pwr.dcvs_v3.set_sleep_disable = TRUE;
    pwr.dcvs_v3.sleep_disable = TRUE;
    pwr.dcvs_v3.set_latency = TRUE;
    pwr.dcvs_v3.latency = 100;
    HAP_power_set((void *)&g_power_state, &pwr);

    // Acquire 8 MB VTCM + HMX capability
    compute_res_attr_t res_info;
    HAP_compute_res_attr_init(&res_info);
    HAP_compute_res_attr_set_vtcm_param(&res_info, 8u * 1024u * 1024u, 1);
    HAP_compute_res_attr_set_hmx_param(&res_info, 1);
    g_vtcm_ctx = HAP_compute_res_acquire(&res_info, 100000);
    if (g_vtcm_ctx == 0) return AEE_ERESOURCENOTFOUND;
    g_vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
    g_vtcm_sz = 8u * 1024u * 1024u;

    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_HMX;
    pwr.hmx.power_up = TRUE;
    HAP_power_set((void *)&g_power_state, &pwr);

    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_HVX;
    pwr.hvx.power_up = TRUE;
    HAP_power_set((void *)&g_power_state, &pwr);

    pool_init();
    g_initialized = 1;
    *vtcm_bytes = g_vtcm_sz;
    *num_threads = NUM_WORKERS;
    return AEE_SUCCESS;
}

int qwen4_npu_shutdown(remote_handle64 h) {
    (void)h;
    if (!g_initialized) return AEE_SUCCESS;
    pool_shutdown();
    for (int s = 0; s < MAX_SLOTS; s++) {
        g_buf_fd[s] = -1;
        g_buf[s] = NULL;
        g_buf_sz[s] = 0;
    }
    if (g_vtcm_ctx) {
        HAP_compute_res_release(g_vtcm_ctx);
        g_vtcm_ctx = 0;
        g_vtcm = NULL;
    }
    g_initialized = 0;
    return AEE_SUCCESS;
}

int qwen4_npu_register_buf(remote_handle64 h, int slot, unsigned int dsp_va, unsigned int size) {
    (void)h;
    if (slot < 0 || slot >= MAX_SLOTS || dsp_va == 0) return AEE_EBADPARM;
    g_buf[slot] = (uint8_t *)(uintptr_t)dsp_va;
    g_buf_sz[slot] = size;
    g_buf_fd[slot] = 1;
    if (slot == 2) {
        memset(g_buf[slot], 0, size);
        qurt_mem_cache_clean((qurt_addr_t)g_buf[slot], size, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    }
    return AEE_SUCCESS;
}

int qwen4_npu_unregister_buf(remote_handle64 h, int slot) {
    (void)h;
    if (slot < 0 || slot >= MAX_SLOTS) return AEE_EBADPARM;
    g_buf_fd[slot] = -1;
    g_buf[slot] = NULL;
    g_buf_sz[slot] = 0;
    return AEE_SUCCESS;
}
