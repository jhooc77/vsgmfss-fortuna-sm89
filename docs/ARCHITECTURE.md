# Architecture & Kernel Design (`v3.1.0`)

This document describes the **100% Pure SM89 CUDA Dynamic Any-Resolution (`480p–4K`)** architecture used by `profile="native-kernel"` to deliver lossless GMFSS Base interpolation (`4.94 ms` at `640×480`, `6.37 ms` at `854×480`, `12.88 ms` at `1280×720`, `28.45–28.68 ms` at `1920×1080`, `59.12 ms` at `2560×1440`, and native 4K `3840×2160` support on an undervolted RTX 4070 Ti at `2505 / 11251 MHz`) with **Zero TensorRT, Zero Triton, and Zero CuPy**.

---

## 1. Dynamic Any-Resolution `ceil64` Geometry

Any even input `(W_out, H_out) >= (128, 128)` runs directly on native SM89 CUDA Graphs with zero CPU padding/cropping and zero RGB round-trip on compatible YUV420P8/P10:
- **Exact Stock GMFSS Base `scale=1.0` Mapping**:
  - `H_pad = ceil64(H_out)`, `W_pad = ceil64(W_out)`
  - `L1 = (H_pad / 2, W_pad / 2)`, `L2 = (H_pad / 4, W_pad / 4)`, `L3 = (H_pad / 8, W_pad / 8)`, `Coarse = (H_pad / 16, W_pad / 16)`
- **Zero-Regression Specialization Hierarchy**:
  - Exact `1920×1080` (`1088×1920`) preserves dedicated 1080p fast-path kernels (`0.000 ms` regression; `28.45–28.68 ms/pair`).
  - Resolutions with `W_out == W_pad` (e.g., `640×480`, `1280×720`, `1920×800`, `2560×1440`, `3840×2160`) hit specialized 1D-Y bilinear fast paths.
  - Arbitrary non-64-aligned widths (e.g., `854×480`, `1440×1080`, `1080×1920`, `130×128`) run exact `align_corners=False` 2D bilinear resampling natively inside `yuv_to_endpoints` and `tail_yuv_fused` with bounded periodic-mirror reflection.
- **Dynamic L2 Band Scheduling**: `FeatureNet`, `MetricNet`, and `GridNet` automatically scale band counts to stay L2-resident and within tight VRAM envelopes (`329 MB` at 480p, `813 MB` at 720p, `1.71 GB` at 1080p, `2.78 GB` at 1440p, `4.53 GB` at 4K) with **`0`-LSB** banded-vs-unbanded parity.

---

## 2. Design Principles & AD104 Silicon Physics

On an undervolted RTX 4070 Ti (`AD104`, 60 SMs, `2505 MHz` core / `11251 MHz` memory, 48 MB L2, 65,536 registers/SM):
- **FP16→FP32 Tensor Core (`HMMA.16816.F32`) theoretical ceiling**: **`153.91 TFLOPS`** (empirical dense GEMM ceiling: **`153.05 TFLOPS`**, 99.4%).
- **FP16→FP16 (`HMMA.16816.F16`)**: empirically identical throughput (`153.14 TFLOPS`, ratio `0.999×`) while increasing optical flow EPE by `+11.7%` → **permanently banned (`0 HMMA16`)**.
- **FP8 `E4M3→FP32` (`QMMA.16832.F32`)**: `305.92 TFLOPS` hardware peak (`1.999×`), but empirically fails GMFSS fidelity (GridNet Row 2 alone hits `IsoMaxY = 54–66`, and GMFlow outlier crest factors of `7–18×` produce `75k–621k` flow vectors `> 0.5 px`) → **permanently banned (`0 QMMA`)**.
- **Winograd `F(2×2, 3×3)` vs Direct 4-CTA/SM IGEMM**: Closed-form AM-GM analysis + empirical profiling across 4 Winograd variants proved AD104's 65K register file and L2 write bandwidth cap Winograd below our **`124–128 TFLOPS`** 3–4 CTA/SM Direct SM89 kernels — except on GridNet's initial `X00` joined layer, where Winograd `F(2×2)` is retained as an accuracy lock (`IsoMaxY = 1`).

Every custom CUDA DLL satisfies strict automated SASS & AST invariants (`nvcc -Xptxas -v` + `cuobjdump --dump-sass`):
- **`0 B` stack frame, `0 B` spill stores/loads, `0 LDL`, `0 STL`, `0 HMMA16`, `0 QMMA`, `0 sm75_xmma`, `0` hot-loop `CALL`** across all `232` active GPU kernels.
- **100% CUDA-Graph capture safe**: pre-capture `cudaFuncSetAttribute` carveouts, zero host syncs inside capture, private prepare graph pools, workspace pointer freeze locking after graph capture, and device-side `const float* d_t` dynamic timestep updates for arbitrary rational frame rates.
- **Explicit `weights_only=True`** across all checkpoint loads (`29/29`), with per-key shape schema validation and post-cast FP16/FP32 finiteness checks.

---

## 3. Stage-by-Stage Pipeline (11 Native DLLs)

### 1. Front-End YUV Upload, Multi-Factor Graph Scheduler & Host I/O (`encoder_l2_engine.dll`, `plane_copy.dll`, `pinned_pair.py`, `yuv.py`, `player.py`)
- **Zero-Triton Dynamic CUDA `yuv_to_endpoints`** (1080p fast path `0.0522 ms` + generic 1D-Y & 2D bilinear paths for any even `(W, H) >= (128, 128)`, bounded reflection) converts packed YUV420P8/P10 directly into phase-16 `H_pad × W_pad` HWC8 + ImageNet-normalized `(H_pad/2) × (W_pad/2)` NHWC in one pass.
- **Decoupled Multi-Factor CUDA Graphs**: `prepare[0..1]` → `shared[0..1]` (`GMFlow` + `MetricNet`, run **once per source pair**) → `synth[bank][j]` (`Projection + GridNet + Tail YUV`, driven by a 4-byte device `d_t` update for `2×`, `3×`, `4×`, and arbitrary rational FPS like `23.976 → 60 fps` with `0` graph fallbacks).
- **Concurrency, Timing & Lifetime Safety**: per-frame `synth_events[bank][j]` overlap AVX2 `_mm256_store_si256` plane unpack with GPU execution; `_submit_lock` and GPU completion fences guard mapped pinned-host buffers on early teardown and seek; exact DirectShow `_DurationNum/_DurationDen` interval splitting preserves PotPlayer presentation clock sync across seeks and dropped input frames.

### 2. Standalone Zero-TRT `GMFlow` Encoder (`encoder_l2_engine.cu/.dll`, `phaseC_encoder.py`)
- Dynamic `(H, W)` standalone SM89 `encoder1` (`35` kernels, `1.186 ms` at 1080p):
  - Fused **Epilogue Chan-Welford Pass-1 stats** + **512-thread tree finalize** (exact IEEE Newton-Raphson `rsqrt`).
  - Cancellation-safe **FP32 Prologue `InstanceNorm2d + ReLU`** overlapped with `B cp.async` inside 3-CTA/SM `BK=32` 2D-Halo convolutions.
  - Drops redundant `trident_conv/Conv_1` (coarse features are bit-exact `fine[:, :, ::2, ::2]`).

### 3. Dynamic L2-Resident `FeatureNet` (`feature_l2_engine.cu/.dll`, `phaseB_feature.py`)
- Multi-band L2-resident engine (`8` kernels, `1.244 ms` at 1080p) running `Conv1 → Conv2 → Conv3(s=2)` per band followed by `Conv4 → Conv5 → Conv6`, with dynamic-width `Conv1` tiling and **`0.0` bitwise band-seam** across all resolutions.

### 4. Motion Transformer, FlashAttention-2 & Flow Refinement (`cuda_fa2.cu/.dll`, `motion_sm89.cu/.dll`, `phaseB_fa2.py`, `phaseC_motion.py`, `folded_flow.py`)
- **100% On-Device Geometry Construction**: `_Windows`, `FullFlow`, `NativeFlow`, and `FoldedFlow` build all window/scatter/tile/position tables directly on CUDA with zero CPU tensor math.
- **SM89 FlashAttention-2 (`cuda_fa2.dll`, 22 kernels)**: Packed shifted sub-windows eliminate all `-100` masked FLOPs; `64×64` + `32×64` SM89 kernels with `LDG.E.128.CONSTANT` weights, XOR-swizzled `ldmatrix.x4`, inline NR `rcp`/`rsqrt`, `: "memory"` `cp.async` fences, and dedicated single-pointer (`half* __restrict__ Q_Out`) in-place cross kernels for small fine windows (`win_len <= 384`, e.g. 480p/720p) eliminating register-saturation hangs and pointer-aliasing UB.
- **SM89 Fused FFN & Flow Ops (`motion_sm89.dll`, 27 kernels)**: `BM=128` 2M/warp `0`-barrier Fine FFN (`127–128.2 TFLOPS`), `BM=128` Global Correlation & Propagation (`split_k=8` with safe short-sequence clamping), direct-LDG Mask 3×3 + fused 1×1+Convex4× Upsampler, and zero-concat Local Flow `R4 + R1`.

### 5. Dynamic Shrinking-Halo `MetricNet` (`metric_l2_engine.cu/.dll`, `phaseB_metric.py`)
- Splits L1 into dynamic L2-resident horizontal bands with exact shrinking halo (`RF=5`) for **`0.0` bitwise band-seam parity** (`8` kernels, `1.162 ms` at 1080p, `123.7 TFLOPS`, fused `tanhf(x) * 10`).

### 6. Dest-Pull Projection, Versioned-ABI `GridNet` & Dynamic Fused Tail YUV (`native_projection*.dll`, `gridnet_l2_engine.cu/.dll`, `tail_yuv_fused.cu/.dll`)
- **Dynamic Alignment-Safe Projection (`projection.cu`, `native_projection*.dll`)**: `projection_scales_t_dt_hw` computes FP32 `L1/L2/L3` flows and metrics directly from device `const float* d_t`, with compile-time `ALIGNED` vector/scalar dispatch and wrapper alignment guards safely handling arbitrary tensor views.
- **Versioned-ABI SM89 `GridNet` (`gridnet_l2_engine.dll`, 21 kernels, 49 PE exports)**:
  - Preserves all 24 legacy 120-byte exports alongside `gridnet_l2_abi_version()` (`2`), `gridnet_l2_workspace_v2_bytes()` (`136`), and 23 `*_v2` dynamic exports validated via `gridnet_abi_ready()` before launch.
  - Unified stage-1/2 gather planning, workspace pointer locking during/after CUDA Graph capture, isolated temporary scratch for `verify_band_seam_bitwise`, Dual-Stream CUDA-Graph DAG overlap, and Winograd `F(2×2)` `X00` accuracy lock (`IsoMaxY = 1`).
- **Dynamic Fused Tail + `ceil64 → (H, W)` Bilinear + BT.709 YUV420P8/P10 (`tail_yuv_fused.dll`, 16 kernels)**: Permanent-SMEM interior weights (`24 KB`), 2-row `cp.async.cg` streaming, coalesced `STG.128` mapped-host `Y`, and L2-resident 12-tap Lanczos3/Bicubic `U/V` with valid-column bounds & bounded periodic-mirror reflection safe down to `130×128`.

### 7. Consistent Zero-TRT Fallback (`faithful.py`, `yuv.py`, `__init__.py`, `projection.py`)
- Odd dimensions, `< 128` dimensions, missing DLLs, or non-SM89 GPUs (e.g., Ampere SM86/SM80) route consistently across both RGB and YUV to `PyTorchGMFSSBase` backed by pure-PyTorch CUDA attention/flow (`FullFlow(use_triton=False)`) and a built-in NaN-safe pure-PyTorch CUDA softsplat (`_project_pair_torch_cuda`) when `projection.dll` is unavailable or incompatible — requiring zero TensorRT, Triton, or CuPy.
