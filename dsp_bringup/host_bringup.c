#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "remote.h"
#include "qwen4_dsp.h"

int main(void) {
    printf("=== Galaxy S25 Ultra Bare-Metal Hexagon v79 Bringup ===\n");

    struct remote_rpc_control_unsigned_module data;
    data.domain = CDSP_DOMAIN_ID;
    data.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&data, sizeof(data));
    printf("remote_session_control(UNSIGNED_MODULE): rc=0x%x\n", rc);

    remote_handle64 h = 0;
    rc = qwen4_dsp_open(qwen4_dsp_URI "&_dom=cdsp", &h);
    printf("qwen4_dsp_open: rc=0x%x handle=0x%llx\n", rc, (unsigned long long)h);
    if (rc != 0) return 1;

    uint32_t vtcm_bytes = 0, hmx_lock_api = 0, hmx_us = 0, hvx_us = 0;
    float hmx_max_err = -1.0f, hvx_dot_err = -1.0f;

    rc = qwen4_dsp_test_hardware(h, &vtcm_bytes, &hmx_lock_api, &hmx_us, &hmx_max_err, &hvx_us, &hvx_dot_err);
    printf("qwen4_dsp_test_hardware: rc=0x%x\n", rc);
    printf("  VTCM acquired : %u bytes (%.2f MB)\n", vtcm_bytes, vtcm_bytes / (1024.0 * 1024.0));
    printf("  HMX lock API  : %u (1=legacy, 2=lock3, 3=lock4)\n", hmx_lock_api);
    printf("  HVX 1000x4096 : %u us | dot err = %.4f\n", hvx_us, hvx_dot_err);
    if (hmx_us > 0) {
        double flops = 1000.0 * 2.0 * 32.0 * 512.0 * 64.0;
        double tflops = flops / ((double)hmx_us * 1e6);
        printf("  HMX 1000x32x512x64 FP16: %u us (%.2f TFLOPS) | max_err = %.5f\n", hmx_us, tflops, hmx_max_err);
    } else {
        printf("  HMX test      : skipped/failed (max_err=%.4f)\n", hmx_max_err);
    }

    qwen4_dsp_close(h);
    return 0;
}
