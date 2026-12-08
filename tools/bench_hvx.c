#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include "remote.h"
#include "rpcmem.h"
#include "qwen4_npu.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

int main(void) {
    struct remote_rpc_control_unsigned_module udata = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &udata, sizeof(udata));
    remote_handle64 h = 0;
    if (qwen4_npu_open(qwen4_npu_URI "&_dom=cdsp", &h) != 0) { printf("open fail\n"); return 1; }
    unsigned int vtcm = 0, thr = 0;
    if (qwen4_npu_init(h, &vtcm, &thr) != 0) { printf("init fail\n"); return 1; }

    rpcmem_init();
    uint32_t M = 16384, K = 2048; // 18.87 MB HQ4_0 matrix (bigger than 8 MB L2/VTCM!)
    uint32_t row_b = (K >> 7) * 72;
    uint32_t w_sz = M * row_b;
    uint32_t work_sz = 4 * 1024 * 1024;
    uint8_t *W = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, w_sz);
    uint8_t *work = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, work_sz);
    int wfd = rpcmem_to_fd(W), xfd = rpcmem_to_fd(work);

    struct dma_buf_sync s0 = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW };
    ioctl(wfd, DMA_BUF_IOCTL_SYNC, &s0);
    srand(42);
    for (uint32_t i = 0; i < M * (K >> 7); i++) {
        uint8_t *blk = W + (size_t)i * 72;
        for (int j = 0; j < 64; j++) blk[j] = (uint8_t)(rand() & 0xFF);
        __fp16 sc[4] = { (__fp16)0.03f, (__fp16)0.02f, (__fp16)0.04f, (__fp16)0.025f };
        memcpy(blk + 64, sc, 8);
    }
    struct dma_buf_sync s1 = { DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW };
    ioctl(wfd, DMA_BUF_IOCTL_SYNC, &s1);

    float *x = (float *)work;
    float *y = (float *)(work + 65536);
    for (uint32_t i = 0; i < K; i++) x[i] = ((float)(rand() % 200) - 100.0f) * 0.01f;

    uint64_t va0 = 0, va3 = 0;
    remote_mem_map(CDSP_DOMAIN_ID, wfd, 0, (uint64_t)(uintptr_t)W, w_sz, &va0);
    remote_mem_map(CDSP_DOMAIN_ID, xfd, 0, (uint64_t)(uintptr_t)work, work_sz, &va3);
    qwen4_npu_register_buf(h, 0, (uint32_t)va0, w_sz);
    qwen4_npu_register_buf(h, 3, (uint32_t)va3, work_sz);

    // Warmup + accuracy check against FP32 reference on first 16 rows
    qwen4_npu_gemv_hq4(h, 0, 0, 0, 65536, M, K);
    double max_err = 0, max_ref = 0;
    for (uint32_t r = 0; r < 16; r++) {
        double ref = 0;
        const uint8_t *row = W + (size_t)r * row_b;
        for (uint32_t b = 0; b < (K >> 7); b++) {
            const uint8_t *blk = row + b * 72;
            __fp16 sc[4]; memcpy(sc, blk + 64, 8);
            const float *xb = x + (b << 7);
            for (int j = 0; j < 32; j++) {
                ref += ((int)(blk[j] & 0xF) - 8) * (float)sc[0] * xb[j];
                ref += ((int)(blk[j] >> 4)  - 8) * (float)sc[2] * xb[j + 64];
            }
            for (int j = 32; j < 64; j++) {
                ref += ((int)(blk[j] & 0xF) - 8) * (float)sc[1] * xb[j];
                ref += ((int)(blk[j] >> 4)  - 8) * (float)sc[3] * xb[j + 64];
            }
        }
        double e = fabs((double)y[r] - ref);
        if (e > max_err) max_err = e;
        if (fabs(ref) > max_ref) max_ref = fabs(ref);
    }
    printf("Accuracy (16 rows): max_err=%.5f rel=%.5f y[0]=%.4f\n", max_err, max_err / (max_ref + 1e-6), y[0]);

    int iters = 20;
    double t0 = now_ms();
    for (int it = 0; it < iters; it++) qwen4_npu_gemv_hq4(h, 0, 0, 0, 65536, M, K);
    double dt = (now_ms() - t0) / iters;
    printf("Hexagon v79 HVX qf32 GEMV (%ux%u = %.2f MB): %.2f ms -> %.2f GB/s\n",
           M, K, w_sz / 1e6, dt, (w_sz / 1e6) / dt);

    // Benchmark HMX Batched Prefill GEMM (T=32, M=12288, K=2048 -> 1.61 GFLOPs!)
    uint32_t T = 32, HM = 12288;
    uint32_t x_off = 0, y_off = 512 * 1024;
    for (uint32_t i = 0; i < T * K; i++) x[i] = ((float)(rand() % 200) - 100.0f) * 0.01f;
    qwen4_npu_gemm_hmx_hq4(h, 0, 0, x_off, y_off, T, HM, K);
    double th0 = now_ms();
    for (int it = 0; it < 10; it++) qwen4_npu_gemm_hmx_hq4(h, 0, 0, x_off, y_off, T, HM, K);
    double dth = (now_ms() - th0) / 10.0;
    double gflops = (2.0 * T * HM * K) / (dth * 1e6);
    printf("Hexagon v79 HMX Prefill GEMM (T=%u, %ux%u): %.2f ms -> %.1f GFLOPS (%.2f ms/tok)\n",
           T, HM, K, dth, gflops, dth / T);

    qwen4_npu_shutdown(h);
    qwen4_npu_close(h);
    return 0;
}
