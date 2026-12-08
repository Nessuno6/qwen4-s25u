"""
Fast vectorized GGUF -> Bare-Metal Hexagon v79 (HQ4_0) packer for Qwen4-35B-A3B + Engram.

Outputs in <out_dir>:
  1. qwen4_dense.bin   (~1.3 GB)  : All F32 norms/SSM/routers + HQ4_0 dense layers & lm_head
  2. qwen4_experts.bin (~18.1 GB) : 40 x 256 contiguous 4KB-aligned HQ4_0 expert blobs (1,769,472 B each)
  3. qwen4_engram.bin  (~11.5 GB) : 160,003,584 x 72B HQ4_0 Engram table (streamed from UFS, 0 MB RAM)
  4. qwen4_embed.bin   (~540 MB)  : 248,320 x 2,176B Q8_0 token embeddings (streamed from UFS, 0 MB RAM)
  5. qwen4_vocab.bin   (~10 MB)   : Binary BPE vocab + merges + special tokens for zero-dep C host

HQ4_0 block format (128 weights -> 72 bytes):
  - bytes [0..63] : packed 4-bit signed+8 nibbles. byte j holds (q[j]+8) in low4, (q[j+64]+8) in high4.
  - bytes [64..71]: 4 x float16 scales for sub-blocks [0..31], [32..63], [64..95], [96..127].
"""

import os
import sys
import struct
import time
import numpy as np

GGUF_TYPE_FMT = {
    0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2),
    4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
    10: ('Q', 8), 11: ('q', 8), 12: ('d', 8),
}

# GGML type IDs present in AD-Q6_K
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q6_K = 14
GGML_BF16 = 30

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n)

def read_val(f, t, want_arrays=False):
    if t == 8:
        return read_str(f)
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        if not want_arrays and n > 256:
            if et == 8:
                for _ in range(n):
                    l = struct.unpack('<Q', f.read(8))[0]
                    f.seek(l, 1)
            else:
                f.seek(n * GGUF_TYPE_FMT[et][1], 1)
            return None
        if et == 8:
            return [read_str(f) for _ in range(n)]
        fmt, sz = GGUF_TYPE_FMT[et]
        return list(struct.unpack(f'<{n}{fmt}', f.read(n * sz)))
    fmt, sz = GGUF_TYPE_FMT[t]
    return struct.unpack('<' + fmt, f.read(sz))[0]

def parse_gguf(paths):
    kv = {}
    tensors = {}
    want_kv = {
        'qwen4exp.ple.layer_multipliers',
        'qwen4exp.ple.head_offsets',
        'qwen4exp.ple.head_vocab_sizes',
        'qwen4exp.ple.eos_token_id',
        'tokenizer.ggml.tokens',
        'tokenizer.ggml.merges',
        'tokenizer.ggml.eos_token_id',
        'tokenizer.ggml.bos_token_id',
    }
    for p in paths:
        with open(p, 'rb') as f:
            assert f.read(4) == b'GGUF'
            ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
            for _ in range(nkv):
                k = read_str(f).decode('utf-8')
                vt = struct.unpack('<I', f.read(4))[0]
                v = read_val(f, vt, want_arrays=(k in want_kv))
                if k in want_kv:
                    kv[k] = v
            tlist = []
            for _ in range(nt):
                name = read_str(f).decode('utf-8')
                nd = struct.unpack('<I', f.read(4))[0]
                dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
                tt, off = struct.unpack('<IQ', f.read(12))
                tlist.append((name, dims, tt, off))
            data_start = (f.tell() + 31) & ~31
            for name, dims, tt, off in tlist:
                tensors[name] = (p, data_start + off, dims, tt)
    return kv, tensors

def ggml_row_bytes(tt, n_elem):
    if tt == GGML_F32: return n_elem * 4
    if tt == GGML_F16 or tt == GGML_BF16: return n_elem * 2
    if tt == GGML_Q8_0: return (n_elem // 32) * 34
    if tt == GGML_Q6_K: return (n_elem // 256) * 210
    raise ValueError(f"Unsupported ggml type {tt}")

def dequant_q8_0(raw, n_blocks):
    # Each block: 2B fp16 d + 32B int8 qs
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
    qs = b[:, 2:].view(np.int8).astype(np.float32)           # (n_blocks, 32)
    return (qs * d).reshape(-1)

def dequant_q6_k(raw, n_blocks):
    # Each Q6_K block (256 weights = 210 bytes):
    #   ql[128] (bytes 0..127), qh[64] (bytes 128..191), scales[16] int8 (bytes 192..207), d fp16 (bytes 208..209)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = b[:, 0:128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)      # (N, 16)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)  # (N, 1)

    # Reshape into 2 halves of 128 elements each
    ql = ql.reshape(n_blocks, 2, 64)
    qh = qh.reshape(n_blocks, 2, 32)
    sc = sc.reshape(n_blocks, 2, 8)

    q1 = ((ql[:, :, 0:32] & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32
    q2 = ((ql[:, :, 32:64] & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32
    q3 = ((ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32
    q4 = ((ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32

    # Combine into (N, 2, 4, 32) -> (N, 2, 8, 16)
    q = np.stack([q1, q2, q3, q4], axis=2).reshape(n_blocks, 2, 8, 16).astype(np.float32)
    out = q * sc[:, :, :, None] * d[:, :, None, None]
    return out.reshape(-1)

def dequant_bf16(raw, n_elem):
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def dequant_tensor_bytes(raw, tt, n_elem):
    if tt == GGML_F32:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if tt == GGML_BF16:
        return dequant_bf16(raw, n_elem)
    if tt == GGML_Q8_0:
        return dequant_q8_0(raw, n_elem // 32)
    if tt == GGML_Q6_K:
        return dequant_q6_k(raw, n_elem // 256)
    raise ValueError(f"Unsupported type {tt}")

def quant_hq4_0(f32_arr):
    """
    Pack float32 array (length multiple of 128) into HQ4_0 bytes (72 bytes per 128 weights).
    Layout per 128 weights:
      bytes [0..63]: lo4 = q[0..63]+8, hi4 = q[64..127]+8
      bytes [64..71]: 4 x float16 scales (one per 32 weights)
    """
    n = f32_arr.size
    assert n % 128 == 0
    nb = n // 128
    # Compute scales per 32-element sub-block: shape (nb, 4, 32)
    g = f32_arr.reshape(nb, 4, 32)
    amax = np.max(np.abs(g), axis=2, keepdims=True)  # (nb, 4, 1)
    scales = amax / 7.0
    inv_s = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.clip(np.rint(g * inv_s), -8, 7).astype(np.int8) + 8  # uint in [0..15]
    q_u8 = q.astype(np.uint8).reshape(nb, 128)
    packed = (q_u8[:, :64] | (q_u8[:, 64:] << 4))  # (nb, 64)
    sc_f16 = scales.reshape(nb, 4).astype(np.float16).view(np.uint8).reshape(nb, 8)
    out = np.empty((nb, 72), dtype=np.uint8)
    out[:, :64] = packed
    out[:, 64:] = sc_f16
    return out.tobytes()

def quant_hq4_0_from_q8_0_fast(raw, n_elem):
    """Fast direct Q8_0 -> HQ4_0 without full float32 intermediate blowup."""
    f32 = dequant_q8_0(raw, n_elem // 32)
    return quant_hq4_0(f32)

def read_tensor_f32(tensors, name, fhs):
    p, off, dims, tt = tensors[name]
    n_elem = int(np.prod(dims))
    nb = ggml_row_bytes(tt, n_elem)
    f = fhs[p]
    f.seek(off)
    raw = f.read(nb)
    return dequant_tensor_bytes(raw, tt, n_elem), dims

def pack_vocab(kv, out_path):
    tokens = kv['tokenizer.ggml.tokens']
    merges = kv['tokenizer.ggml.merges']
    eos_id = kv.get('tokenizer.ggml.eos_token_id', 248046)
    bos_id = kv.get('tokenizer.ggml.bos_token_id', 248044)
    with open(out_path, 'wb') as f:
        f.write(b'Q4VB')
        f.write(struct.pack('<IIII', len(tokens), len(merges), bos_id, eos_id))
        for tok in tokens:
            f.write(struct.pack('<H', len(tok)))
            f.write(tok)
        for m in merges:
            f.write(struct.pack('<H', len(m)))
            f.write(m)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB, {len(tokens)} tokens, {len(merges)} merges)")

def pack_embed(tensors, fhs, out_path):
    # Copy token_embd.weight verbatim (Q8_0, 248320 x 2048 -> 248320 x 2176 bytes)
    p, off, dims, tt = tensors['token_embd.weight']
    assert tt == GGML_Q8_0 and dims == (2048, 248320)
    total_bytes = 248320 * (2048 // 32) * 34
    f = fhs[p]
    f.seek(off)
    with open(out_path, 'wb') as out:
        rem = total_bytes
        while rem > 0:
            chunk = f.read(min(rem, 64 * 1024 * 1024))
            out.write(chunk)
            rem -= len(chunk)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")

def pack_engram(kv, tensors, fhs, out_path):
    t0 = time.time()
    p, off, dims, tt = tensors['per_layer_token_embd.weight']
    assert tt == GGML_Q8_0 and dims[0] == 128
    n_rows = dims[1]
    row_in_bytes = (128 // 32) * 34  # 136 bytes
    mults = kv['qwen4exp.ple.layer_multipliers']
    offs = kv['qwen4exp.ple.head_offsets']
    vsizes = kv['qwen4exp.ple.head_vocab_sizes']
    ple_eos = kv.get('qwen4exp.ple.eos_token_id', 248044)
    assert len(mults) == 3 and len(offs) == 16 and len(vsizes) == 16

    f = fhs[p]
    f.seek(off)
    with open(out_path, 'wb') as out:
        # 4096-byte header
        hdr = bytearray(4096)
        struct.pack_into('<4sQQI', hdr, 0, b'Q4EG', n_rows, 128, ple_eos)
        struct.pack_into('<3Q', hdr, 32, *mults)
        struct.pack_into('<16Q', hdr, 64, *offs)
        struct.pack_into('<16Q', hdr, 192, *vsizes)
        out.write(hdr)

        chunk_rows = 262144  # ~35 MB read, ~18.8 MB write per chunk
        done = 0
        while done < n_rows:
            cur = min(chunk_rows, n_rows - done)
            raw = f.read(cur * row_in_bytes)
            out.write(quant_hq4_0_from_q8_0_fast(raw, cur * 128))
            done += cur
            if (done // chunk_rows) % 100 == 0 or done == n_rows:
                pct = 100.0 * done / n_rows
                print(f"  Engram: {pct:5.1f}% ({done}/{n_rows}) [{time.time()-t0:.1f}s]", flush=True)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB) in {time.time()-t0:.1f}s")

def pack_dense(tensors, fhs, out_path):
    """
    Pack all dense tensors (non-MoE-routed) into a single flat file with a simple
    directory table at offset 0 (64 KB header):
      Magic 'Q4DN', uint32 num_entries,
      entries[num_entries]: char name[64], uint64 offset, uint64 nbytes, uint32 dtype (0=F32, 1=HQ4_0), uint32 dim0, uint32 dim1, uint32 pad
    All tensor payloads are 128-byte aligned (for direct HVX vector loads!).
    """
    t0 = time.time()
    # Select all tensors for layers 0..39 + global non-blk (excluding token_embd, per_layer_token_embd, and *_exps.weight)
    names = []
    for name in sorted(tensors.keys()):
        if name in ('token_embd.weight', 'per_layer_token_embd.weight'):
            continue
        if name.startswith('blk.40.'):
            continue
        if '_exps.weight' in name:
            continue
        names.append(name)

    HEADER_SIZE = 131072
    assert len(names) * 96 + 16 <= HEADER_SIZE

    entries = []
    with open(out_path, 'wb') as out:
        out.write(b'\x00' * HEADER_SIZE)
        for idx, name in enumerate(names):
            arr, dims = read_tensor_f32(tensors, name, fhs)
            # Keep 1D tensors, norms, conv1d, router gates (ffn_gate_inp), ssm_a, ssm_dt as F32;
            # quantize 2D linear projections (with dim0 % 128 == 0 and n_elem >= 4096) to HQ4_0!
            is_router = name.endswith('ffn_gate_inp.weight')
            is_conv = 'conv1d' in name
            use_q4 = (len(dims) == 2 and dims[0] % 128 == 0 and arr.size >= 4096 and not is_router and not is_conv)
            if use_q4:
                payload = quant_hq4_0(arr)
                dtype = 1
            else:
                payload = arr.astype(np.float32).tobytes()
                dtype = 0

            # Align to 128 bytes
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
                print(f"  Dense: {idx+1}/{len(names)} ({out.tell()/1e9:.2f} GB) [{time.time()-t0:.1f}s]", flush=True)

        # Write header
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

def pack_experts(tensors, fhs, out_path):
    """
    Pack all 40 layers x 256 experts into contiguous 4KB-aligned blobs:
      blob(layer, exp) = [gate(512x2048 HQ4_0) | up(512x2048 HQ4_0) | down(2048x512 HQ4_0)]
      Each blob is exactly 1,769,472 bytes (432 x 4096 bytes!).
    Offset of (layer, exp) = (layer * 256 + exp) * 1,769,472.
    """
    t0 = time.time()
    EXPERT_BYTES = 3 * 512 * 2048 // 128 * 72  # 1,769,472
    assert EXPERT_BYTES == 1769472 and EXPERT_BYTES % 4096 == 0

    with open(out_path, 'wb') as out:
        for layer in range(40):
            # Read each of the 3 3D tensors (256 experts) for this layer
            p_g, off_g, dims_g, tt_g = tensors[f'blk.{layer}.ffn_gate_exps.weight']
            p_u, off_u, dims_u, tt_u = tensors[f'blk.{layer}.ffn_up_exps.weight']
            p_d, off_d, dims_d, tt_d = tensors[f'blk.{layer}.ffn_down_exps.weight']
            assert dims_g == (2048, 512, 256) and dims_u == (2048, 512, 256) and dims_d == (512, 2048, 256)

            exp_elem = 2048 * 512
            eb_g = ggml_row_bytes(tt_g, exp_elem)
            eb_u = ggml_row_bytes(tt_u, exp_elem)
            eb_d = ggml_row_bytes(tt_d, exp_elem)

            fg, fu, fd = fhs[p_g], fhs[p_u], fhs[p_d]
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

            print(f"  Experts layer {layer+1:2d}/40 done ({out.tell()/1e9:.2f} GB) [{time.time()-t0:.1f}s]", flush=True)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB) in {time.time()-t0:.1f}s")

def main():
    if len(sys.argv) < 3:
        print("Usage: pack_qwen4.py <out_dir> <gguf1> [gguf2 ...]")
        sys.exit(1)
    out_dir = sys.argv[1]
    ggufs = sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)

    print("Parsing GGUF headers...", flush=True)
    kv, tensors = parse_gguf(ggufs)
    print(f"Loaded {len(tensors)} tensors from {len(ggufs)} shards.", flush=True)

    fhs = {p: open(p, 'rb') for p in ggufs}
    try:
        pack_vocab(kv, os.path.join(out_dir, 'qwen4_vocab.bin'))
        pack_embed(tensors, fhs, os.path.join(out_dir, 'qwen4_embed.bin'))
        pack_dense(tensors, fhs, os.path.join(out_dir, 'qwen4_dense.bin'))
        pack_engram(kv, tensors, fhs, os.path.join(out_dir, 'qwen4_engram.bin'))
        pack_experts(tensors, fhs, os.path.join(out_dir, 'qwen4_experts.bin'))
    finally:
        for f in fhs.values():
            f.close()
    print("ALL PACKING COMPLETE!", flush=True)

if __name__ == '__main__':
    main()
