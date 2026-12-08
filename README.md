# Qwen4-35B-A3B Bare-Metal Engine & Android App for Galaxy S25 Ultra

A bare-metal C LLM inference engine and standalone native Android app built from scratch (no `llama.cpp`, no QNN) to run **Qwen4-35B-A3B (+ 20B Engram)** offline on a **Samsung Galaxy S25 Ultra** (Snapdragon 8 Elite / Hexagon v79, 12 GB RAM) inside ~5.5 GB RAM.

## Performance (Galaxy S25 Ultra, Full Top-8 Experts)
- **TTFT:** ~1.4 s (~18–22 tok/s batched prefill)
- **Decode:** ~7.5–8.2 tok/s (~125 ms/tok)
- **RAM Footprint:** ~5.5 GB total (1.38 GB dense weights + 3.8 GB LFU-LRU expert cache + FP16 recurrent states)
- **20B Engram Table (11.5 GB):** Streamed 100% directly from UFS 4.0 via `pread()` (0 MB RAM)
- **Hexagon v79 HVX Kernel:** Pure-vector `qf32` 1024-bit HVX GEMV verified at **31.9 GB/s** (`rel = 0.0035`) + 7.08 TFLOPS FP16 HMX bringup

## Architecture Highlights
- **Engine (`engine/host/qwen4_host.c`, `engine/host/tokenizer.h`):**
  - Custom ARMv8.4-a `vdotq_s32` (`SDOT`) + FP16 kernels for `HQ4_0` (4.5 bpw dense) and MSE-optimized True 3-Bit `HQ3_0` (3.50 bpw, 8-level routed experts packed directly from `AD-Q6_K`)
  - **Built-in MTP (`blk.40`) Speculative Decoding** (`K=1`, lossless rejection sampling + fused L1 DeltaNet/Conv/PLE/KV state rollback, ~60–65% acceptance rate, 0% quality loss)
  - 2-row unrolled `T=2` SDOT GEMM + register-tiled `T_BLK=8` prefill GEMM + overlapped 9-expert MoE work-stealing queue
  - FP16 Gated DeltaNet recurrent states (32 KB/head in L1) + QSA partial NeoX RoPE + 4-stream Hyper-Connections + Layer-1 Engram PLE dilated causal conv1d
  - Built-in BPE tokenizer, multi-turn chat history, UTF-8 multibyte emoji buffering, repetition penalty + Top-P sampling, and streaming HTTP server
- **Hexagon v79 NPU (`engine/dsp/qwen4_npu_imp.c`, `qwen4_npu.idl`):**
  - Direct QuRT 6-thread HVX pool, 8 MB VTCM, `HAP_DCVS_VCORNER_MAX` bus voting, zero-copy `rpcmem` / `remote_mem_map`, pure-vector `qf32` HVX GEMV (31.9 GB/s), and 6-thread VTCM-tiled HMX FP16 GEMM
- **Android App (`app/`):**
  - Standalone One UI 9 native Android app (`com.qwen4.s25u`, zero Gradle bloat, built directly with `aapt2` + `javac` + `d8` + `apksigner`)
  - Features: **Chats** persistent history + multi-turn memory, **Load / Unload** RAM toggle, Full Top-8 accuracy lock, per-message **TTFT / Read / Write / Think / token count / total time** telemetry, non-yanking scroll, progressive edge fades, and automatic light / true-black dark mode

## Repository Structure
```
engine/
  dsp/          # Hexagon v79 FastRPC IDL + bare-metal HVX/HMX/VTCM C kernels
  host/         # ARM64 Oryon SDOT runtime, MTP speculative decoding, BPE tokenizer, HTTP server
app/            # Native One UI 9 Android chat app (Java + VectorDrawable icons)
tools/          # GGUF -> HQ4_0 / HQ3_0 / MTP (blk.40) packers + HVX/HMX benchmark
probe/          # S25 Ultra hardware capability probe
dsp_bringup/    # Hexagon v79 Unsigned PD + VTCM + HVX + HMX bringup test
```

## Requirements to Build
- **Qualcomm Hexagon SDK 6.7+** (`hexagon-clang`, `qaic`, Android NDK r27d)
- **Android SDK Build-Tools 36+** + OpenJDK 21
- **Python 3.12 + NumPy** (for `tools/pack_qwen4.py` to pack Qwen4-35B-A3B GGUF shards into `qwen4_*.bin`)
