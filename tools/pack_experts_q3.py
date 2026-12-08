"""
Fast 8-thread GGUF (AD-Q6_K) -> True 3-Bit HQ3_0 (3.50 bpw, 8 levels [-4..+3]) expert packer.
Uses 3-point MSE-optimal scale search per 32-element group directly from AD-Q6_K (zero double-quantization!).
"""
import os
import sys
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen4 import parse_gguf, ggml_row_bytes, dequant_tensor_bytes

def quant_hq3_0(f32_arr):
    n = f32_arr.size
    nb = n // 128
    g = f32_arr.reshape(nb, 4, 32)
    amax = np.max(np.abs(g), axis=2, keepdims=True)
    base_sc = amax * np.float32(1.0 / 3.5)

    # Fast 3-point MSE-optimal scale search (covers both Gaussian & heavy-tailed blocks!)
    best_sc = base_sc * np.float32(0.88)
    best_err = np.full((nb, 4, 1), np.inf, dtype=np.float32)
    for mult in (0.78, 0.88, 0.98):
        sc = base_sc * np.float32(mult)
        inv = np.where(sc > 0.0, np.float32(1.0) / sc, np.float32(0.0))
        q = np.clip(np.rint(g * inv), -4.0, 3.0)
        diff = g - q * sc
        err = np.einsum('ijk,ijk->ij', diff, diff)[:, :, None]
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc, best_sc)

    inv_s = np.where(best_sc > 0.0, np.float32(1.0) / best_sc, np.float32(0.0))
    u = (np.clip(np.rint(g * inv_s), -4.0, 3.0).astype(np.int8) + 4).astype(np.uint8).reshape(nb, 128)

    lo = u & 3
    hi = (u >> 2) & 1
    lo_packed = lo[:, 0:32] | (lo[:, 32:64] << 2) | (lo[:, 64:96] << 4) | (lo[:, 96:128] << 6)
    hi_r = hi.reshape(nb, 8, 16)
    hi_packed = (
        hi_r[:, 0, :] | (hi_r[:, 1, :] << 1) | (hi_r[:, 2, :] << 2) | (hi_r[:, 3, :] << 3) |
        (hi_r[:, 4, :] << 4) | (hi_r[:, 5, :] << 5) | (hi_r[:, 6, :] << 6) | (hi_r[:, 7, :] << 7)
    )
    sc_f16 = best_sc.reshape(nb, 4).astype(np.float16).view(np.uint8).reshape(nb, 8)
    out = np.empty((nb, 56), dtype=np.uint8)
    out[:, 0:32]  = lo_packed
    out[:, 32:48] = hi_packed
    out[:, 48:56] = sc_f16
    return out.tobytes()

def proc_expert(args):
    rg, ru, rd, tt_g, tt_u, tt_d = args
    exp_elem = 2048 * 512
    g = quant_hq3_0(dequant_tensor_bytes(rg, tt_g, exp_elem))
    u = quant_hq3_0(dequant_tensor_bytes(ru, tt_u, exp_elem))
    d = quant_hq3_0(dequant_tensor_bytes(rd, tt_d, exp_elem))
    return g + u + d

def main():
    out_path = sys.argv[1]
    ggufs = sys.argv[2:]
    t0 = time.time()
    kv, tensors = parse_gguf(ggufs)
    fhs = {p: open(p, 'rb') for p in ggufs}
    pool = ThreadPoolExecutor(max_workers=8)
    try:
        with open(out_path, 'wb') as out:
            for layer in range(40):
                p_g, off_g, _, tt_g = tensors[f'blk.{layer}.ffn_gate_exps.weight']
                p_u, off_u, _, tt_u = tensors[f'blk.{layer}.ffn_up_exps.weight']
                p_d, off_d, _, tt_d = tensors[f'blk.{layer}.ffn_down_exps.weight']
                exp_elem = 2048 * 512
                eb_g = ggml_row_bytes(tt_g, exp_elem)
                eb_u = ggml_row_bytes(tt_u, exp_elem)
                eb_d = ggml_row_bytes(tt_d, exp_elem)
                fg, fu, fd = fhs[p_g], fhs[p_u], fhs[p_d]
                fg.seek(off_g); raw_g = fg.read(256 * eb_g)
                fu.seek(off_u); raw_u = fu.read(256 * eb_u)
                fd.seek(off_d); raw_d = fd.read(256 * eb_d)
                tasks = [
                    (raw_g[e*eb_g:(e+1)*eb_g], raw_u[e*eb_u:(e+1)*eb_u], raw_d[e*eb_d:(e+1)*eb_d], tt_g, tt_u, tt_d)
                    for e in range(256)
                ]
                for blob in pool.map(proc_expert, tasks):
                    out.write(blob)
                print(f"  HQ3_0 layer {layer+1:2d}/40 done ({out.tell()/1e9:.2f} GB) [{time.time()-t0:.1f}s]", flush=True)
    finally:
        pool.shutdown()
        for f in fhs.values():
            f.close()
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB) in {time.time()-t0:.1f}s")

if __name__ == '__main__':
    main()
