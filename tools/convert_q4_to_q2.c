#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>

#define N_EXPERTS    10240
#define N_BLOCKS     24576
#define EXP_Q4_BYTES 1769472ULL
#define EXP_Q2_BYTES 1179648ULL
#define N_THREADS    8

static int g_fin, g_fout;
static volatile int g_next = 0;

static void *worker(void *p) {
    (void)p;
    uint8_t *in_buf  = (uint8_t *)aligned_alloc(4096, EXP_Q4_BYTES);
    uint8_t *out_buf = (uint8_t *)aligned_alloc(4096, EXP_Q2_BYTES);
    for (;;) {
        int e = __sync_fetch_and_add(&g_next, 1);
        if (e >= N_EXPERTS) break;
        off_t ioff = (off_t)((uint64_t)e * EXP_Q4_BYTES);
        off_t ooff = (off_t)((uint64_t)e * EXP_Q2_BYTES);
        if (pread(g_fin, in_buf, EXP_Q4_BYTES, ioff) != (ssize_t)EXP_Q4_BYTES) {
            fprintf(stderr, "pread failed at expert %d\n", e);
            break;
        }
        for (int b = 0; b < N_BLOCKS; b++) {
            const uint8_t *src = in_buf + (size_t)b * 72;
            uint8_t *dst = out_buf + (size_t)b * 48;
            __fp16 sc16[4];
            memcpy(sc16, src + 64, 8);
            float w[4][32];
            float s0 = (float)sc16[0], s1 = (float)sc16[1], s2 = (float)sc16[2], s3 = (float)sc16[3];
            for (int j = 0; j < 32; j++) {
                uint8_t b0 = src[j], b1 = src[j + 32];
                w[0][j] = (float)((int)(b0 & 0xF) - 8) * s0;
                w[1][j] = (float)((int)(b1 & 0xF) - 8) * s1;
                w[2][j] = (float)((int)(b0 >> 4)  - 8) * s2;
                w[3][j] = (float)((int)(b1 >> 4)  - 8) * s3;
            }
            uint8_t q[4][32];
            __fp16 out_sc[4], out_mn[4];
            for (int g = 0; g < 4; g++) {
                float mn = w[g][0], mx = w[g][0];
                for (int j = 1; j < 32; j++) {
                    if (w[g][j] < mn) mn = w[g][j];
                    if (w[g][j] > mx) mx = w[g][j];
                }
                float sc = (mx - mn) * (1.0f / 3.0f);
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                out_sc[g] = (__fp16)sc;
                out_mn[g] = (__fp16)mn;
                for (int j = 0; j < 32; j++) {
                    int v = (int)lrintf((w[g][j] - mn) * inv);
                    if (v < 0) v = 0; else if (v > 3) v = 3;
                    q[g][j] = (uint8_t)v;
                }
            }
            for (int j = 0; j < 32; j++) {
                dst[j] = (uint8_t)(q[0][j] | (q[1][j] << 2) | (q[2][j] << 4) | (q[3][j] << 6));
            }
            memcpy(dst + 32, out_sc, 8);
            memcpy(dst + 40, out_mn, 8);
        }
        pwrite(g_fout, out_buf, EXP_Q2_BYTES, ooff);
        if ((e + 1) % 2048 == 0) printf("Converted %d/%d experts\n", e + 1, N_EXPERTS);
    }
    free(in_buf);
    free(out_buf);
    return NULL;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 3) { fprintf(stderr, "Usage: %s src_q4 dst_q2\n", argv[0]); return 1; }
    g_fin  = open(argv[1], O_RDONLY);
    g_fout = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (g_fin < 0 || g_fout < 0) { perror("open"); return 1; }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    pthread_t th[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) pthread_create(&th[i], NULL, worker, NULL);
    for (int i = 0; i < N_THREADS; i++) pthread_join(th[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Done! Converted %d experts in %.1f s (%.2f GB)\n", N_EXPERTS, dt, (N_EXPERTS * (double)EXP_Q2_BYTES) / 1e9);
    close(g_fin);
    close(g_fout);
    return 0;
}
