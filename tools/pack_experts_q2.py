import os, sys, time
import numpy as np

SRC = r"C:\Users\deang\Software\Qwen4 for s25U\packed\qwen4_experts.bin"
DST = r"C:\Users\deang\Software\Qwen4 for s25U\packed\qwen4_experts_q2.bin"

N_EXPERTS = 40 * 256
EXP_Q4_BYTES = 1769472   # 24576 blocks * 72 B
EXP_Q2_BYTES = 1179648   # 24576 blocks * 48 B
N_BLOCKS_PER_EXP = 24576
BATCH = 64               # 64 experts = 113 MB per chunk

t0 = time.time()
with open(SRC, "rb") as fin, open(DST, "wb") as fout:
    for start in range(0, N_EXPERTS, BATCH):
        cnt = min(BATCH, N_EXPERTS - start)
        raw = np.frombuffer(fin.read(cnt * EXP_Q4_BYTES), dtype=np.uint8)
        blks = raw.reshape(cnt * N_BLOCKS_PER_EXP, 72)

        # Unpack HQ4_0 -> float32 (N, 4, 32)
        p = blks[:, :64]
        lo = (p & 0x0F).astype(np.int8) - 8
        hi = (p >> 4).astype(np.int8) - 8
        sc = np.frombuffer(np.ascontiguousarray(blks[:, 64:72]).tobytes(), dtype=np.float16).reshape(-1, 4).astype(np.float32)

        w = np.empty((blks.shape[0], 4, 32), dtype=np.float32)
        w[:, 0, :] = lo[:, :32] * sc[:, 0:1]
        w[:, 1, :] = lo[:, 32:] * sc[:, 1:2]
        w[:, 2, :] = hi[:, :32] * sc[:, 2:3]
        w[:, 3, :] = hi[:, 32:] * sc[:, 3:4]

        # Quantize asymmetric 2-bit per 32-group: q in {0, 1, 2, 3}
        wmin = w.min(axis=2, keepdims=True)
        wmax = w.max(axis=2, keepdims=True)
        qsc  = (wmax - wmin) / 3.0
        inv  = np.where(qsc > 1e-12, 1.0 / qsc, 0.0)
        q    = np.clip(np.rint((w - wmin) * inv), 0, 3).astype(np.uint8)

        # Pack 4 groups into 32 bytes: g0 bits[1:0], g1 bits[3:2], g2 bits[5:4], g3 bits[7:6]
        packed = (q[:, 0, :] | (q[:, 1, :] << 2) | (q[:, 2, :] << 4) | (q[:, 3, :] << 6))

        out = np.empty((blks.shape[0], 48), dtype=np.uint8)
        out[:, :32]   = packed
        out[:, 32:40] = qsc[:, :, 0].astype(np.float16).view(np.uint8)
        out[:, 40:48] = wmin[:, :, 0].astype(np.float16).view(np.uint8)
        fout.write(out.tobytes())

        if ((start + cnt) % 1024 == 0) or (start + cnt == N_EXPERTS):
            dt = time.time() - t0
            print(f"Packed {start + cnt}/{N_EXPERTS} experts ({dt:.1f}s)", flush=True)

print(f"Done! {DST} = {os.path.getsize(DST) / 1e9:.2f} GB")
