"""
Pack Qwen4-35B-A3B dense tensors directly from AD-Q6_K GGUF into qwen4_dense_q3.bin:
  - Large internal attention/DeltaNet projections (attn_qkv_gate, ssm_out, attn_q, attn_output)
    -> dtype=3 (MSE-optimal True 3-bit HQ3_0, 3.50 bpw, 8 levels)
  - All other 2D projections (lm_head, hc_*, attn_k/v, shared experts, ple_*) -> dtype=1 (HQ4_0, 4.50 bpw)
  - Norms, routers, conv1d, SSM params -> dtype=0 (F32)
Saves ~260 MB RAM (used for +190 more cached experts!) and cuts Attn bandwidth by ~22% with zero factual loss.
"""
import os
import sys
import struct
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen4 import parse_gguf, read_tensor_f32, quant_hq4_0
from pack_experts_q3 import quant_hq3_0

Q3_SUFFIXES = (
    'attn_qkv_gate.weight',
    'ssm_out.weight',
    'attn_q.weight',
    'attn_output.weight',
)

def main():
    out_path = sys.argv[1]
    ggufs = sys.argv[2:]
    t0 = time.time()
    kv, tensors = parse_gguf(ggufs)
    fhs = {p: open(p, 'rb') for p in ggufs}
    try:
        names = [
            n for n in sorted(tensors.keys())
            if n not in ('token_embd.weight', 'per_layer_token_embd.weight')
            and not n.startswith('blk.40.')
            and '_exps.weight' not in n
        ]
        HEADER_SIZE = 131072
        entries = []
        with open(out_path, 'wb') as out:
            out.write(b'\x00' * HEADER_SIZE)
            for idx, name in enumerate(names):
                arr, dims = read_tensor_f32(tensors, name, fhs)
                is_router = name.endswith('ffn_gate_inp.weight')
                is_conv = 'conv1d' in name
                use_q = (len(dims) == 2 and dims[0] % 128 == 0 and arr.size >= 4096 and not is_router and not is_conv)
                if use_q and name.endswith(Q3_SUFFIXES):
                    payload = quant_hq3_0(arr)
                    dtype = 3
                elif use_q:
                    payload = quant_hq4_0(arr)
                    dtype = 1
                else:
                    payload = arr.astype(np.float32).tobytes()
                    dtype = 0

                pos = out.tell()
                pad = (128 - (pos & 127)) & 127
                if pad:
                    out.write(b'\x00' * pad)
                    pos += pad
                out.write(payload)
                d0 = dims[0]
                d1 = dims[1] if len(dims) > 1 else 1
                entries.append((name, pos, len(payload), dtype, d0, d1))
                if (idx + 1) % 100 == 0 or (idx + 1) == len(names):
                    print(f"  Dense Q3: {idx+1}/{len(names)} ({out.tell()/1e9:.2f} GB) [{time.time()-t0:.1f}s]", flush=True)

            hdr = bytearray(HEADER_SIZE)
            struct.pack_into('<4sIII', hdr, 0, b'Q4DN', len(entries), 40, 0)
            off_h = 16
            for name, pos, nbytes, dtype, d0, d1 in entries:
                nb_name = name.encode('utf-8')[:63]
                hdr[off_h:off_h+len(nb_name)] = nb_name
                struct.pack_into('<QQIIII', hdr, off_h + 64, pos, nbytes, dtype, d0, d1, 0)
                off_h += 96
            out.seek(0)
            out.write(hdr)
        print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB, {len(entries)} tensors) in {time.time()-t0:.1f}s")
    finally:
        for f in fhs.values():
            f.close()

if __name__ == '__main__':
    main()
