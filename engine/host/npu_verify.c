#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>

#include "remote.h"
#include "rpcmem.h"
#include "qwen4_npu.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v; memcpy(&v, &h, 2); return (float)v;
}

static float ref_dot_hq4(const uint8_t *row, const float *x, int K) {
    float acc = 0.0f;
    for (int b = 0; b < K / 128; b++) {
        const uint8_t *blk = row + b * 72;
        uint16_t sc16[4]; memcpy(sc16, blk + 64, 8);
        float s0 = fp16_to_f32(sc16[0]), s1 = fp16_to_f32(sc16[1]);
        float s2 = fp16_to_f32(sc16[2]), s3 = fp16_to_f32(sc16[3]);
        const float *xb = x + b * 128;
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
    return acc;
}

int main(void) {
    struct remote_rpc_control_unsigned_module udata = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &udata, sizeof(udata));

    remote_handle64 npu = 0;
    int rc = qwen4_npu_open(qwen4_npu_URI "&_dom=cdsp", &npu);
    printf("open: rc=0x%x\n", rc);
    if (rc) return 1;

    unsigned int vtcm_b = 0, nthr = 0;
    rc = qwen4_npu_init(npu, &vtcm_b, &nthr);
    printf("init: rc=0x%x vtcm=%.2f MB threads=%u\n", rc, vtcm_b / (1024.0 * 1024.0), nthr);
    if (rc) return 1;

    rpcmem_init();
    struct stat st;
    stat("/data/local/tmp/qwen4/qwen4_dense.bin", &st);
    uint32_t dsz = (uint32_t)st.st_size;
    uint8_t *dense = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, dsz);
    uint8_t *stage = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 32u * 1024u * 1024u);
    uint8_t *state = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 64u * 1024u * 1024u);
    uint8_t *work  = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 64u * 1024u * 1024u);
    printf("rpcmem_alloc: dense=%p (%.2f GB) stage=%p state=%p work=%p\n", dense, dsz/1e9, stage, state, work);
    if (!dense || !stage || !state || !work) return 1;

    // Read first 20 MB of dense_bin just to get header + real weights for test
    int fd = open("/data/local/tmp/qwen4/qwen4_dense.bin", O_RDONLY);
    read(fd, dense, 20 * 1024 * 1024);
    close(fd);

    uint64_t va0=0, va1=0, va2=0, va3=0;
    int r0 = remote_mem_map(CDSP_DOMAIN_ID, rpcmem_to_fd(dense), 0, (uint64_t)(uintptr_t)dense, dsz, &va0);
    int r1 = remote_mem_map(CDSP_DOMAIN_ID, rpcmem_to_fd(stage), 0, (uint64_t)(uintptr_t)stage, 32u*1024u*1024u, &va1);
    int r2 = remote_mem_map(CDSP_DOMAIN_ID, rpcmem_to_fd(state), 0, (uint64_t)(uintptr_t)state, 64u*1024u*1024u, &va2);
    int r3 = remote_mem_map(CDSP_DOMAIN_ID, rpcmem_to_fd(work),  0, (uint64_t)(uintptr_t)work,  64u*1024u*1024u, &va3);
    printf("remote_mem_map: r0=0x%x(va=0x%llx) r1=0x%x(va=0x%llx) r2=0x%x(va=0x%llx) r3=0x%x(va=0x%llx)\n",
           r0, (unsigned long long)va0, r1, (unsigned long long)va1, r2, (unsigned long long)va2, r3, (unsigned long long)va3);
    if (r0 || r1 || r2 || r3) return 1;

    qwen4_npu_register_buf(npu, 0, (uint32_t)va0, dsz);
    qwen4_npu_register_buf(npu, 1, (uint32_t)va1, 32u*1024u*1024u);
    qwen4_npu_register_buf(npu, 2, (uint32_t)va2, 64u*1024u*1024u);
    qwen4_npu_register_buf(npu, 3, (uint32_t)va3, 64u*1024u*1024u);

    // Put synthetic HQ4_0 matrix [4096 x 2048] into stage (slot 1) and test HVX GEMV accuracy + bandwidth!
    const uint32_t M = 4096, K = 2048;
    const uint32_t row_b = (K / 128) * 72;
    for (uint32_t r = 0; r < M; r++) {
        uint8_t *row = stage + (size_t)r * row_b;
        for (uint32_t b = 0; b < K / 128; b++) {
            uint8_t *blk = row + b * 72;
            for (int j = 0; j < 64; j++) blk[j] = (uint8_t)((((r + b + j) % 15) & 0xF) | ((((r * 3 + b + j) % 15) & 0xF) << 4));
            uint16_t sc[4] = { 0x3400, 0x3000, 0x3200, 0x2E00 }; // ~0.25, 0.125, 0.1875, 0.09375
            memcpy(blk + 64, sc, 8);
        }
    }
    float *x = (float *)(work + 0);
    float *y = (float *)(work + 65536);
    for (uint32_t i = 0; i < K; i++) x[i] = sinf((float)i * 0.13f);

    // Warmup + accuracy check
    rc = qwen4_npu_gemv_hq4(npu, 1, 0, 0, 65536, M, K);
    float max_err = 0.0f, max_ref = 0.0f;
    for (uint32_t r = 0; r < M; r++) {
        float ref = ref_dot_hq4(stage + (size_t)r * row_b, x, K);
        float err = fabsf(y[r] - ref);
        if (err > max_err) max_err = err;
        if (fabsf(ref) > max_ref) max_ref = fabsf(ref);
    }
    printf("gemv_hq4 [%ux%u]: rc=0x%x max_err=%.5f (max_ref=%.3f, rel=%.5f)\n", M, K, rc, max_err, max_ref, max_err / (max_ref + 1e-6f));

    // Bandwidth benchmark (200 iters)
    double t0 = now_ms();
    for (int it = 0; it < 200; it++) qwen4_npu_gemv_hq4(npu, 1, 0, 0, 65536, M, K);
    double t1 = now_ms();
    double ms = (t1 - t0) / 200.0;
    double gbps = ((double)M * row_b) / (ms * 1e6);
    printf("gemv_hq4 speed: %.3f ms/call (%.2f GB/s effective weight BW across 6x HVX!)\n", ms, gbps);

    qwen4_npu_shutdown(npu);
    qwen4_npu_close(npu);
    return 0;
}
