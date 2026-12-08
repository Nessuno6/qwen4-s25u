import struct, sys, os

GGUF_TYPE_FMT = {
    0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2),
    4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
    10: ('Q', 8), 11: ('q', 8), 12: ('d', 8),
}
GGML_TYPE_NAMES = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1',
    8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K',
    14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS',
    19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS',
    29: 'IQ1_M', 30: 'BF16',
}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', errors='replace')

def read_val(f, t):
    if t == 8:
        return read_str(f)
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        if n > 64:
            if et == 8:
                for _ in range(n):
                    l = struct.unpack('<Q', f.read(8))[0]
                    f.seek(l, 1)
            else:
                f.seek(n * GGUF_TYPE_FMT[et][1], 1)
            return f"<array[{n}] of type {et}>"
        return [read_val(f, et) for _ in range(n)]
    fmt, sz = GGUF_TYPE_FMT[t]
    return struct.unpack('<' + fmt, f.read(sz))[0]

def inspect(path):
    print(f"=== {os.path.basename(path)} ({os.path.getsize(path)/1e9:.2f} GB) ===")
    with open(path, 'rb') as f:
        magic = f.read(4)
        ver, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
        print(f"magic={magic} ver={ver} tensors={n_tensors} kv={n_kv}")
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack('<I', f.read(4))[0]
            v = read_val(f, vt)
            if not k.startswith('tokenizer.ggml.tokens') and not k.startswith('tokenizer.ggml.merges') and not k.startswith('tokenizer.ggml.token_type'):
                s = str(v)
                if len(s) > 120: s = s[:120] + '...'
                print(f"  KV {k} = {s}")
        print(f"  --- Tensors ({n_tensors}) ---")
        by_type = {}
        shown = 0
        for i in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
            tt, off = struct.unpack('<IQ', f.read(12))
            tn = GGML_TYPE_NAMES.get(tt, f'T{tt}')
            by_type[tn] = by_type.get(tn, 0) + 1
            if ('blk.0.' in name or 'blk.2.' in name or 'blk.3.' in name or not name.startswith('blk.')) and shown < 120:
                print(f"    {name:55s} {str(dims):24s} {tn:8s} off={off}")
                shown += 1
        print("  Quant type counts:", by_type)

for p in sys.argv[1:]:
    inspect(p)
