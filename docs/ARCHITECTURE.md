# Architecture & Kernel Design

This document describes the **100% Pure SM89 CUDA** architecture (`v3.0.0`) used by `profile="native-kernel"` to deliver lossless 1080p GMFSS Base interpolation (`28.3–29.2 ms/pair` at `2×`, `40.6–41.6 ms/pair` at `3×` on an undervolted RTX 4070 Ti at `2505 MHz / 11251 MHz`) with **Zero TensorRT, Zero Triton, and Zero CuPy** while boosting 10-bit PSNR by **`+11.2 to +13.3 dB`** and cutting Flow EPE by **`21.7×`** over Stock Upstream GMFSS Base FP16.

---

## Design Principles & AD104 Silicon Physics

On an unlocked RTX 4070 Ti (`AD104`, 60 SMs, `2505 MHz` core / `11251 MHz` memory, 48 MB L2, 65,536 registers/SM):
- **FP16→FP32 Tensor Core (`HMMA.16816.F32`) theoretical ceiling**: **`153.91 TFLOPS`** (empirical dense GEMM ceiling: **`153.05 TFLOPS`**, 99.4%).
- **FP16→FP16 (`HMMA.16816.F16`)**: empirically identical throughput (`153.14 TFLOPS`, ratio `0.999×`) while increasing optical flow EPE by `+11.7%` → **permanently banned (`0 HMMA16`)**.
- **FP8 `E4M3→FP32` (`QMMA.16832.F32`)**: `305.92 TFLOPS` hardware peak (`1.999×`), but empirically fails GMFSS fidelity (GridNet Row 2 alone hits `IsoMaxY = 54–66`, and GMFlow outlier crest factors of `7–18×` produce `75k–621k` flow vectors `> 0.5 px`) → **permanently banned (`0 QMMA`)**.
- **Winograd `F(2×2, 3×3)` vs Direct 4-CTA/SM IGEMM**: Closed-form AM-GM analysis + empirical profiling across 4 Winograd variants (in-SMEM 256T/512T, 2-CTA `BN=32`, 3-step L2-banded, and 1D `F(1×2)`) proved that AD104's 65K register file and L2 write bandwidth cap Winograd below our **`124–128 TFLOPS`** 3–4 CTA/SM Direct SM89 kernels — except on GridNet's initial `X00` joined layer, where Winograd `F(2×2)` is retained as an accuracy lock (`IsoMaxY = 1`).

Every custom CUDA DLL satisfies strict automated SASS & AST invariants (`nvcc -Xptxas -v` + `cuobjdump --dump-sass`):
- **`0 B` stack frame, `0 B` spill stores/loads, `0 LDL`, `0 STL`, `0 HMMA16`, `0 QMMA`, `0 sm75_xmma`, `0` hot-loop `CALL`**.
- **100% CUDA-Graph capture safe**: pre-capture `cudaFuncSetAttribute` carveouts, zero host syncs inside capture, private prepare graph pools preventing cross-bank scratch aliasing, and device-side `const float* d_t` dynamic timestep updates for arbitrary rational frame rates.
- **Explicit `weights_only=True`** across all checkpoint loads, with per-key shape schema validation and post-cast FP16/FP32 finiteness checks.

---

## Stage-by-Stage Pipeline (11 Native DLLs)

### 1. Front-End YUV Upload, Multi-Factor Graph Scheduler & Host I/O (`encoder_l2_engine.dll`, `plane_copy.dll`, `pinned_pair.py`, `yuv.py`)
- **Zero-Triton CUDA `yuv_to_endpoints_1080p`** (`0.0522 ms`, `0` bit mismatch vs reference across all 8 combinations of 8/10-bit × Lanczos/Bicubic × phase-16/RGB) converts packed YUV420P directly into phase-16 `1088×1920` HWC8 + ImageNet-normalized `544×960` NHWC in one pass.
- **Decoupled Multi-Factor CUDA Graphs**: `prepare[0..1]` (private graph pools, zero cross-endpoint aliasing) → `shared[0..1]` (`GMFlow` + `MetricNet`, run **once per source pair**) → `synth[bank][j]` (`Projection + GridNet + Tail YUV`, driven by a 4-byte device `d_t` update for `2×`, `3×`, `4×`, and arbitrary rational FPS like `23.976 → 60 fps` with `0` graph fallbacks).
- **Concurrency & Lifetime Safety**: per-frame `synth_events[bank][j]` overlap AVX2 `_mm256_store_si256` plane unpack (`0.15 ms`) with GPU execution; `_submit_lock` and GPU completion fences guard mapped pinned-host buffers on early teardown, out-of-order seek, and 2-frame clips; exact `std.AssumeFPS` / `_DurationNum` / `_DurationDen` / `_SceneChangeNext` / `_SceneChangePrev` CoW metadata preservation.

### 2. Standalone Zero-TRT `GMFlow` Encoder (`encoder_l2_engine.cu/.dll`, `phaseC_encoder.py`)
- Replaces the former TensorRT `encoder1` plan completely (eliminating `4 sm75_xmma`, layout `Reformat`s, and standalone IN passes):
  - Fused **Epilogue Chan-Welford Pass-1 stats** + **512-thread tree finalize** (`44.5 µs` across 15 calls, exact IEEE Newton-Raphson `rsqrt`).
  - Cancellation-safe **FP32 Prologue `InstanceNorm2d + ReLU`** overlapped with `B cp.async` inside 3-CTA/SM `BK=32` 2D-Halo convolutions.
  - Drops redundant `trident_conv/Conv_1` (coarse features are bit-exact `fine[:, :, ::2, ::2]`).
- Runs in **`1.186 ms`** (`0.0` Graph==Eager diff), cutting isolated `encoder1` flow EPE to `0.000924 px`.

### 3. `FeatureNet` (`feature_l2_engine.cu/.dll`, `phaseB_feature.py`)
- 4-band L2-resident engine (`48.05 MiB` workspace, locked address across graph lifetime) running `Conv1 → Conv2 → Conv3(s=2)` per horizontal band followed by `Conv4 → Conv5 → Conv6`.
- `Conv 2/4/6` use `BK=32` 3-CTA/SM 2D-Halo with double-buffered `A` and `b_frag[2]` (**`126.4 TFLOPS`**); `Conv 3/5` use contiguous `BK=32` L1-cached 3-CTA/SM Stride-2 IGEMM; `Conv 1` uses L1-cached `TILES_X=3`.
- Runs in **`1.244 ms`** with **`0.0` bitwise band-seam diff** and **`84.3–87.0 dB`** vs Stock FP32.

### 4. Motion Transformer, FlashAttention-2 & Flow Refinement (`cuda_fa2.cu/.dll`, `motion_sm89.cu/.dll`, `phaseB_fa2.py`, `phaseC_motion.py`)
- **Zero-Triton, Zero-TRT, Zero-cuBLAS**: 100% of steady-state motion runs on `cuda_fa2.dll` (18 kernels) + `motion_sm89.dll` (27 kernels) in **`12.40 ms`** (`0.233 ms` 1-frame state + `12.159 ms` pair flow).
- **SM89 FlashAttention-2 (`cuda_fa2.dll`)**: Packed shifted sub-windows eliminate all `-100` masked attention FLOPs (`-69.4 GFLOPs`); `64×64` (2 CTAs/SM) + `32×64` (3 CTAs/SM, 12w/SM) kernels use `LDG.E.128.CONSTANT` direct weights, XOR-swizzled `ldmatrix.x4`, inline NR `rcp`/`rsqrt` (`0` hot `CALL`), and 1-step-ahead `O *= alpha` overlapped with HMMA.
- **SM89 Fused FFN & Flow Ops (`motion_sm89.dll`)**:
  - **Fine FFN (`BM=128`, 4 warps, 2 M-tiles/warp, `BN=32`, `WP=2`, `0` loop barriers)**: **`127.0–128.2 TFLOPS`** FP32-acc (`5.06 ms` across 6 Fine layers).
  - **Global Correlation (`M2`) & Global Propagation (`M3`, `BM=128`, 16w/SM, `split_k=8`, safe short-seq partition clamp)**: `0.293 ms` + `0.317 ms`.
  - **Zero-TRT Mask 3×3 (`PREF=4`) + Fused 1×1 + Convex 4× Upsampler (`M4`)**: `0.385 ms`.
  - **Zero-Concat Local Flow `R4 + R1` (`M5`) + Aligned/Scalar Window Packer**: `0.196 ms`.
- Cuts 96.1M-vector Flow EPE to **`0.002934 px`** (`max 0.291 px`, **`0` vectors `> 0.5 px`** — `21.7×` lower than Stock FP16).

### 5. 3-Band L2-Resident `MetricNet` (`metric_l2_engine.cu/.dll`, `phaseB_metric.py`)
- Splits `544×960` into 3 horizontal bands (`44.30 MiB < 48 MB L2`) with exact shrinking halo (`RF=5`) for **`0.0` bitwise band-seam parity**.
- `L1–L3` use 3-CTA/SM double-buffered `A` + 1-shot in-place SMEM PReLU + zero-LDG skip (**`123.7 TFLOPS`**); `L0` uses 4-CTA/SM `TH=8 TW=16`; `L4` fuses `BK=32` 3-CTA/SM in-register PReLU + `tanhf(x) * 10`.
- Runs in **`1.162 ms`** with `0.00 dB` accuracy drift vs Stock FP32.

### 6. Dest-Pull Projection, Full Zero-TRT `GridNet` & Fused Tail YUV (`native_projection*.dll`, `gridnet_l2_engine.cu/.dll`, `tail_yuv_fused.cu/.dll`)
- **Dynamic-`d_t` Dest-Pull Softsplat Projection**: `projection_scales_t_dt` computes FP32 `L1/L2/L3` flows and metrics directly from device `const float* d_t`, followed by 8-lane dual-direction CSR build/canonicalize and interleaved gather with fused head PReLU slopes.
- **Full Zero-TRT SM89 `GridNet` (`gridnet_l2_engine.dll`)**:
  - Compile-time `b_rd/b_wr` 4-CTA/SM `BK=32` Direct 3×3 convolutions (`126 regs`, `0 B` spill) across `64/128/192` channels, polyphase `BK=32` 3-CTA/SM stride-2 downsampling, 4-CTA/SM `ConvTranspose2d(4×4, s=2)`, and `X00` Winograd `F(2×2)` accuracy lock (`IsoMaxY = 1`).
  - **Dual-Stream CUDA-Graph DAG** overlaps L2/L3 CSR & gathers, `head3.1`, `down11.1`, Stage 2BC (`res25 || up14+res14+X14`), and 2-band L2-chained `tail_yuv(b0) || tail_pre(b1)` with strict CUDA event error propagation and `try/finally` stream joining.
- **Fused Tail + `1088→1080` Bilinear + BT.709 YUV420P8/P10 (`tail_yuv_fused.dll`)**: Permanent-SMEM interior weights (`24 KB`), 2-row `cp.async.cg` vertical streaming, coalesced `STG.128` mapped-host `Y` + L2-resident 12-tap Lanczos3/Bicubic `U/V`.
- Combined Projection + GridNet + Tail YUV executes in **`12.57–12.64 ms/t`** (`77.26 / 75.80 dB`, **`IsoMaxY = 1`** across all 16 isolated pairs, **`0`-LSB** band seam).

### 7. Dependency-Free `>1080p` Fallback (`faithful.py`, `full_flow.py`, `projection.dll`)
- Clips exceeding `1920×1080` route automatically to `PyTorchGMFSSBase` backed by pure-PyTorch CUDA attention/flow (`FullFlow(use_triton=False)`), on-device coordinate grids (zero CPU tensor allocations), and compiled CUDA `projection.dll` softsplat — verified end-to-end at `2048×1152 YUV420P10` with `tensorrt`, `triton`, and `cupy` absent.
