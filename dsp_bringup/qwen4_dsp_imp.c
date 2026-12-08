#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "HAP_power.h"
#include "HAP_perf.h"
#include "HAP_farf.h"
#include "HAP_compute_res.h"
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "qhblas_hmx.h"
#include "qurt_hmx.h"

#include "qwen4_dsp.h"

int qwen4_dsp_open(const char *uri, remote_handle64 *h) {
    *h = (remote_handle64)0x12345678ULL;
    return AEE_SUCCESS;
}

int qwen4_dsp_close(remote_handle64 h) {
    (void)h;
    return AEE_SUCCESS;
}

int qwen4_dsp_test_hardware(remote_handle64 h,
                            unsigned int *vtcm_bytes_out,
                            unsigned int *hmx_lock_api_out,
                            unsigned int *hmx_us_out,
                            float *hmx_max_err_out,
                            unsigned int *hvx_us_out,
                            float *hvx_dot_err_out) {
    (void)h;
    *vtcm_bytes_out = 0;
    *hmx_lock_api_out = 0;
    *hmx_us_out = 0;
    *hmx_max_err_out = -1.0f;
    *hvx_us_out = 0;
    *hvx_dot_err_out = -1.0f;

    int rc = AEE_SUCCESS;
    int power_state = 0;

    // 1. Vote max DCVS performance
    HAP_power_request_t pwr;
    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_DCVS_v3;
    pwr.dcvs_v3.set_dcvs_enable = TRUE;
    pwr.dcvs_v3.dcvs_enable = TRUE;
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
    HAP_power_set((void *)&power_state, &pwr);

    // 2. Query preemption / HMX lock API
    unsigned int preempt_cap = 0;
    uint32_t lock_api = 1; // 1=legacy, 2=lock3, 3=lock4
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &preempt_cap) == AEE_SUCCESS) {
        if (preempt_cap & HAP_COMPUTE_RES_HMX_LOCK4) lock_api = 3;
        else if (preempt_cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) lock_api = 2;
    }
    *hmx_lock_api_out = lock_api;

    // 3. Acquire full 8 MB VTCM (fallback to 4 MB / 2 MB if smaller available)
    compute_res_attr_t res_info;
    uint32_t ctx_id = 0;
    uint32_t try_sizes[3] = { 8u * 1024u * 1024u, 4u * 1024u * 1024u, 2u * 1024u * 1024u };
    uint32_t acquired_vtcm = 0;
    for (int s = 0; s < 3; s++) {
        HAP_compute_res_attr_init(&res_info);
        HAP_compute_res_attr_set_vtcm_param(&res_info, try_sizes[s], 1);
        if (lock_api == 1) {
            HAP_compute_res_attr_set_hmx_param(&res_info, 1);
        }
        ctx_id = HAP_compute_res_acquire(&res_info, 100000);
        if (ctx_id != 0) {
            acquired_vtcm = try_sizes[s];
            break;
        }
    }
    if (ctx_id == 0) {
        return AEE_ERESOURCENOTFOUND;
    }
    *vtcm_bytes_out = acquired_vtcm;

    uint8_t *vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
    if (!vtcm) {
        HAP_compute_res_release(ctx_id);
        return AEE_ENOMEMORY;
    }

    // Power on HMX + HVX
    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_HMX;
    pwr.hmx.power_up = TRUE;
    HAP_power_set((void *)&power_state, &pwr);

    memset(&pwr, 0, sizeof(pwr));
    pwr.type = HAP_power_set_HVX;
    pwr.hvx.power_up = TRUE;
    HAP_power_set((void *)&power_state, &pwr);

    // 4. Test HVX 1024-bit int8 dot product in VTCM (128 bytes/vec, 4096 elements)
    {
        int8_t *a = (int8_t *)(vtcm + 0);
        int8_t *b = (int8_t *)(vtcm + 4096);
        int32_t ref_sum = 0;
        for (int i = 0; i < 4096; i++) {
            a[i] = (int8_t)((i * 7 + 3) % 15 - 7);
            b[i] = (int8_t)((i * 11 + 5) % 15 - 7);
            ref_sum += (int32_t)a[i] * (int32_t)b[i];
        }
        uint64_t t0 = HAP_perf_get_time_us();
        HVX_Vector acc = Q6_V_vzero();
        for (int rep = 0; rep < 1000; rep++) {
            acc = Q6_V_vzero();
            const HVX_Vector *va = (const HVX_Vector *)a;
            const HVX_Vector *vb = (const HVX_Vector *)b;
            for (int v = 0; v < 4096 / 128; v++) {
                acc = Q6_Vw_vrmpyacc_VwVbVb(acc, va[v], vb[v]);
            }
        }
        uint64_t t1 = HAP_perf_get_time_us();
        *hvx_us_out = (uint32_t)(t1 - t0);

        int32_t lanes[32] __attribute__((aligned(128)));
        *(HVX_Vector *)lanes = acc;
        int32_t hvx_sum = 0;
        for (int i = 0; i < 32; i++) hvx_sum += lanes[i];
        *hvx_dot_err_out = fabsf((float)(hvx_sum - ref_sum));
    }

    // 5. Lock HMX and run real 32x512 * 512x64 FP16 HMX matmul in VTCM!
    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    int hmx_locked = 0;

    if (lock_api == 3) {
        rc = HAP_compute_res_hmx_lock4(ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) {
            *hmx_busy = 1u;
            hmx_locked = 1;
        }
    } else if (lock_api == 2) {
        rc = HAP_compute_res_hmx_lock3(ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) {
            hmx_mutex.lock(hmx_mutex.mutex);
            hmx_locked = 1;
        }
    } else {
        rc = HAP_compute_res_hmx_lock(ctx_id);
        if (rc == AEE_SUCCESS) hmx_locked = 1;
    }

    if (hmx_locked) {
        const uint32_t M = 32, K = 512, N = 64;
        __fp16 *A = (__fp16 *)memalign(128, M * K * sizeof(__fp16));
        __fp16 *B = (__fp16 *)memalign(128, K * N * sizeof(__fp16));
        __fp16 *C = (__fp16 *)memalign(128, M * N * sizeof(__fp16));

        for (uint32_t i = 0; i < M * K; i++) A[i] = (__fp16)(((int)(i % 13) - 6) * 0.05f);
        for (uint32_t i = 0; i < K * N; i++) B[i] = (__fp16)(((int)((i * 3) % 11) - 5) * 0.05f);
        memset(C, 0, M * N * sizeof(__fp16));

        uint8_t *vtcm_A = vtcm;
        uint8_t *vtcm_B = vtcm + 128 * 1024;
        uint8_t *vtcm_bias = vtcm_B + (K * 64 + M * 64) * sizeof(__fp16);
        uint8_t *vtcm_C = vtcm_bias + (32 * 64) * sizeof(__fp16);

        memset(vtcm_bias, 0, 32 * 64 * sizeof(__fp16));
        {
            uint32_t *bias_lo = (uint32_t *)(vtcm_bias);
            uint32_t *bias_hi = (uint32_t *)(vtcm_bias + 128);
            for (int ch = 0; ch < 32; ch++) {
                bias_lo[ch] = 0x00003C00u; // Output bias = 0, Scale = 1.0 (fp16)
                bias_hi[ch] = 0x00000000u; // Input bias = 0, Shape = passthrough
            }
        }
        qhblas_hmx_transfer_row_ahf(A, vtcm_A, K);
        qhblas_hmx_transfer_column_ahf(B, vtcm_B, K, N);

        // Set HMX scale = 1.0f16 (0x3c00) in the 256-byte scale vector at vtcm_bias + 2048?
        // Actually let's check qhl_hmx_example.c lines 360-420 after if err != 0, or set both!
        // First run 1000 iterations for timing!
        uint64_t t0 = HAP_perf_get_time_us();
        for (int rep = 0; rep < 1000; rep++) {
            qhblas_hmx_matrix_matrix_mpy_ahf(vtcm_A, vtcm_B, vtcm_C, C, M, K, N);
        }
        uint64_t t1 = HAP_perf_get_time_us();
        *hmx_us_out = (uint32_t)(t1 - t0);

        float max_err = 0.0f;
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < N; j++) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; k++) {
                    ref += (float)A[i * K + k] * (float)B[k * N + j];
                }
                float err = fabsf((float)C[i * N + j] - ref);
                if (err > max_err) max_err = err;
            }
        }
        *hmx_max_err_out = max_err;

        free(A); free(B); free(C);

        if (lock_api == 3) {
            if (hmx_busy) *hmx_busy = 0u;
            HAP_compute_res_hmx_unlock4(ctx_id, hmx_busy);
        } else if (lock_api == 2) {
            hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(ctx_id);
        }
    }

    HAP_compute_res_release(ctx_id);
    return AEE_SUCCESS;
}
