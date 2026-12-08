"""
Pack Qwen4-35B-A3B built-in MTP (blk.40) layer into:
  - qwen4_mtp_dense.bin   (~27 MB)  : blk.40 norms, routers, eh_proj, full-attn, hc, shared expert (Q4DN format)
  - qwen4_mtp_experts.bin (~453 MB) : 256 contiguous 4KB-aligned HQ4_0 expert blobs (1,769,472 B each)
"""
import os
import sys
import struct
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen4 import parse_gguf, read_tensor_f32, quant_hq4_0, ggml_row_bytes, dequant_tensor_bytes

def pack_mtp(out_dir, gguf_paths):
    t0 = time.time()
    kv, tensors = parse_gguf(gguf_paths)
    fhs = {p: open(p, 'rb') for p in gguf_paths}
    try:
        # 1. Pack blk.40 dense tensors
        names = [n for n in sorted(tensors.keys()) if n.startswith('blk.40.') and '_exps.weight' not in n and '.indexer.' not in n]
        print(f"Packing {len(names)} blk.40 dense tensors...")
        HEADER_SIZE = 16384
        entries = []
        dense_path = os.path.join(out_dir, 'qwen4_mtp_dense.bin')
        with open(dense_path, 'wb') as out:
            out.write(b'\x00' * HEADER_SIZE)
            for name in names:
                arr, dims = read_tensor_f32(tensors, name, fhs)
                is_router = name.endswith('ffn_gate_inp.weight')
                use_q4 = (len(dims) == 2 and dims[0] % 128 == 0 and arr.size >= 4096 and not is_router)
                if use_q4:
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
                print(f"  {name:45s} dims={str(dims):14s} dt={dtype} bytes={len(payload)}")

            hdr = bytearray(HEADER_SIZE)
            struct.pack_into('<4sIII', hdr, 0, b'Q4DN', len(entries), 1, 0)
            off_h = 16
            for name, pos, nbytes, dtype, d0, d1 in entries:
                nb_name = name.encode('utf-8')[:63]
                hdr[off_h:off_h+len(nb_name)] = nb_name
                struct.pack_into('<QQIIII', hdr, off_h + 64, pos, nbytes, dtype, d0, d1, 0)
                off_h += 96
            out.seek(0)
            out.write(hdr)
        print(f"Wrote {dense_path} ({os.path.getsize(dense_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s")

        # 2. Pack blk.40 256 routed experts (HQ4_0)
        t1 = time.time()
        exp_path = os.path.join(out_dir, 'qwen4_mtp_experts.bin')
        p_g, off_g, dims_g, tt_g = tensors['blk.40.ffn_gate_exps.weight']
        p_u, off_u, dims_u, tt_u = tensors['blk.40.ffn_up_exps.weight']
        p_d, off_d, dims_d, tt_d = tensors['blk.40.ffn_down_exps.weight']
        assert dims_g == (2048, 512, 256) and dims_u == (2048, 512, 256) and dims_d == (512, 2048, 256)
        exp_elem = 2048 * 512
        eb_g = ggml_row_bytes(tt_g, exp_elem)
        eb_u = ggml_row_bytes(tt_u, exp_elem)
        eb_d = ggml_row_bytes(tt_d, exp_elem)
        fg, fu, fd = fhs[p_g], fhs[p_u], fhs[p_d]
        with open(exp_path, 'wb') as out:
            for e in range(256):
                fg.seek(off_g + e * eb_g)
                g_f32 = dequant_tensor_bytes(fg.read(eb_g), tt_g, exp_elem)
                fu.seek(off_u + e * eb_u)
                u_f32 = dequant_tensor_bytes(fu.read(eb_u), tt_u, exp_elem)
                fd.seek(off_d + e * eb_d)
                d_f32 = dequant_tensor_bytes(fd.read(eb_d), tt_d, exp_elem)
                out.write(quant_hq4_0(g_f32))
                out.write(quant_hq4_0(u_f32))
                out.write(quant_hq4_0(d_f32))
        print(f"Wrote {exp_path} ({os.path.getsize(exp_path)/1e6:.2f} MB) in {time.time()-t1:.1f}s")
    finally:
        for f in fhs.values():
            f.close()

if __name__ == '__main__':
    out_dir = sys.argv[1]
    ggufs = sys.argv[2:]
    pack_mtp(out_dir, ggufs)
