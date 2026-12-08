import os, struct, time
import numpy as np

SRC = r"C:\Users\deang\Software\Qwen4 for s25U\packed\qwen4_dense.bin"
DST = r"C:\Users\deang\Software\Qwen4 for s25U\packed\qwen4_dense_q2.bin"

TARGETS = (".attn_qkv_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_output.weight")

t0 = time.time()
with open(SRC, "rb") as f:
    hdr = bytearray(f.read(131072))
    magic, n_ents = struct.unpack_from("<4sI", hdr, 0)
    assert magic == b"Q4DN"
    ents = []
    for i in range(n_ents):
        off_h = 16 + i * 96
        name_b, offset, nbytes, dtype, d0, d1, pad = struct.unpack_from("<64sQQIIII", hdr, off_h)
        name = name_b.split(b"\x00", 1)[0].decode("ascii")
        ents.append([name, offset, nbytes, dtype, d0, d1, pad])

    out_chunks = []
    cur_off = 131072
    conv_cnt = 0
    for e in ents:
        name, offset, nbytes, dtype, d0, d1, pad = e
        f.seek(offset)
        raw = f.read(nbytes)
        if dtype == 1 and any(name.endswith(s) for s in TARGETS):
            blks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 72)
            p = blks[:, :64]
            lo = (p & 0x0F).astype(np.int8) - 8
            hi = (p >> 4).astype(np.int8) - 8
            sc = np.frombuffer(np.ascontiguousarray(blks[:, 64:72]).tobytes(), dtype=np.float16).reshape(-1, 4).astype(np.float32)
            w = np.empty((blks.shape[0], 4, 32), dtype=np.float32)
            w[:, 0, :] = lo[:, :32] * sc[:, 0:1]
            w[:, 1, :] = lo[:, 32:] * sc[:, 1:2]
            w[:, 2, :] = hi[:, :32] * sc[:, 2:3]
            w[:, 3, :] = hi[:, 32:] * sc[:, 3:4]

            wmin = w.min(axis=2, keepdims=True)
            wmax = w.max(axis=2, keepdims=True)
            qsc  = (wmax - wmin) / 3.0
            inv  = np.where(qsc > 1e-12, 1.0 / qsc, 0.0)
            q    = np.clip(np.rint((w - wmin) * inv), 0, 3).astype(np.uint8)
            packed = (q[:, 0, :] | (q[:, 1, :] << 2) | (q[:, 2, :] << 4) | (q[:, 3, :] << 6))

            out = np.empty((blks.shape[0], 48), dtype=np.uint8)
            out[:, :32]   = packed
            out[:, 32:40] = qsc[:, :, 0].astype(np.float16).view(np.uint8)
            out[:, 40:48] = wmin[:, :, 0].astype(np.float16).view(np.uint8)
            raw = out.tobytes()
            dtype = 2
            conv_cnt += 1

        # 128-byte align each tensor
        pad_b = (128 - (cur_off % 128)) % 128
        if pad_b:
            out_chunks.append(b"\x00" * pad_b)
            cur_off += pad_b
        e[1] = cur_off
        e[2] = len(raw)
        e[3] = dtype
        out_chunks.append(raw)
        cur_off += len(raw)

    # Rewrite directory header
    for i, e in enumerate(ents):
        off_h = 16 + i * 96
        name_b = e[0].encode("ascii")[:63].ljust(64, b"\x00")
        struct.pack_into("<64sQQIIII", hdr, off_h, name_b, e[1], e[2], e[3], e[4], e[5], e[6])

with open(DST, "wb") as fout:
    fout.write(hdr)
    for c in out_chunks:
        fout.write(c)

print(f"Converted {conv_cnt} attention tensors in {time.time()-t0:.1f}s -> {DST} ({os.path.getsize(DST)/1e9:.2f} GB)")
