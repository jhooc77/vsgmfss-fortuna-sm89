# Architecture & Kernel Design

This document describes the final hybrid **SM89 CUDA + TensorRT `IPluginV3`** architecture used by `profile="native-kernel"` to deliver lossless 1080p 2× GMFSS Base interpolation (`32.1–33.3 ms/pair` on an undervolted RTX 4070 Ti at `2505 MHz / 11251 MHz`) while improving accuracy by `+1.69 to +2.28 dB` over TensorRT FP16.

---

## Design Principles

Profiling the prior TensorRT + Triton pipeline (`nsys` 258-kernel breakdown, TensorRT `EngineInspector` / `IProfiler`, and `cuobjdump --dump-sass`) identified four core bottlenecks:

1. **Triton Register Spills & Masked Attention Waste**: Existing motion kernels had `LDGSTS = 0`, 255-register saturation with `280–1,136 B` per-thread stack spills (`LDL/STL` in inner loops), 1 CTA/SM occupancy, and `43.75%` (Coarse) / `12.09%` (Fine) shifted-window attention wasted on `-100`-masked positions.
2. **48 MB L2 Cache Thrashing**: A single `544×960×64` FP16 activation tensor occupies **66.85 MB (> 48 MB L2)**. Full-frame layer-by-layer execution forced `MetricNet` (`~950 MB`), `FeatureNet`, and GridNet `upXX` (`~802 MB`) to spill to HBM on every layer.
3. **TensorRT Layout Overhead & Legacy Fallbacks**: `encoder1` spent `22.5%` of its runtime in 30 `Reformat` layers around Myelin `InstanceNorm2d`; `mask.plan` spent `27%` in 4 `Shuffle/Reformat` layers; GridNet's Tail executed 33 kernels; and `sm75_xmma` fallbacks persisted across several stages.
4. **Full-Rate FP16→FP32 Tensor Cores**: Every custom SM89 kernel uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`HMMA.16816.F32`) with zero FP16 partial accumulation (`HMMA16 = 0`), simultaneously boosting speed and numerical precision vs Stock FP32.

All custom CUDA and `IPluginV3` kernels satisfy strict static invariants verified via `nvcc -Xptxas -v` and `cuobjdump --dump-sass`:
- **`0 B` stack frame, `0 B` spill stores/loads, `0 LDL`, `0 STL`, `0 HMMA16`** across every kernel.
- **100% CUDA-graph capture safe** (pre-capture `cudaFuncSetAttribute` carveout, zero host syncs, pre-allocated workspaces).

---

## Stage-by-Stage Pipeline

### 1. Front-End Decode, Normalization & Host I/O (`color.py`, `plane_copy.cpp`, `yuv.py`, `pinned_pair.py`)
- Fused endpoint YUV420P → RGB + `1088×1920` phase-16 HWC8 packing + ImageNet-normalized `544×960` NHWC output avoids intermediate FP32 `rgb1080` VRAM round-trips.
- High-priority CUDA stream (`priority=-1`), `weakref.finalize` executor cleanup, consecutive flash-cut skip, and cached AVX2 `_mm256_store_si256` plane unpack (`0.260 → 0.151 ms` on 10-bit 1080p).

### 2. GMFlow Encoder (`encoder_in_plugin.cu/.cpp`, `phaseB_encoder.py`)
- TensorRT `IPluginV3` (`IPluginV3OneBuildV2` with `getAliasedInput(0) -> 0` in-place L2 aliasing):
  - **2D-Halo SM89 `Conv3x3`** (`cp.async.cg` A + `cp.async.ca` B, XOR-swizzled `ldmatrix.x4`, FP32 HMMA, `112–117 TFLOPS`) replacing legacy `sm75_xmma` convs.
  - **HWC8 FP32 `InstanceNorm2d + ReLU [+ Add + ReLU]`** using shifted-sum Chan-Welford reductions, with zero-atomic Pass-1 stats fused directly into `layer2/3` conv epilogues.
  - Drops redundant `trident_conv/Conv_1` (coarse features are bit-exact `fine[:, :, ::2, ::2]`).
- Reduces `encoder1` from `75 → 39` layers and **`31 → 1` Reformat** (`0` backbone/output Reformats), cutting runtime **`2.049 → 1.344 ms` (`1.53×`)** while improving accuracy **`+6.0 to +6.3 dB`** (`74.4–75.4 dB` vs Stock FP32).

### 3. Motion Transformer & Flow Refinement (`cuda_fa2.cu`, `phaseB_fa2.py`, `folded_attention.py`, `flow_kernels.py`, `tuned_local_flow.py`)
- **Packed Shifted Sub-Windows**: Reuses the FFN `Order` scatter to pack boundary sub-windows contiguously, eliminating all `-100` masked attention FLOPs (`-69.4 GFLOPs`).
- **Custom SM89 CUDA FlashAttention-2 (16 kernels, `0 B` spill)**:
  - **Branchless `64×64` (2 CTAs/SM, 32 KB SMEM)**: `cp.async.cg` double-buffered SMEM, XOR-swizzled `ldmatrix.x4`, FP32 `mma.m16n8k16.f32`, folded `O *= alpha`, single-load `K === V` + full-FP32 separate `K != V` for Fine & paired passes (`117–120 TFLOPS`).
  - **High-Occupancy `32×64` (3 CTAs/SM = 12 warps/SM, 168 regs)**: doubles CTA count (`256 → 512` on `B=2`, `128 → 256` on `B=1`) for Coarse single-pass blocks.
- **Mask & Local Flow**: Folded `W_k` into `q_proj` in `local_prop`, 2-layer 136ch→144ch HWC8 `mask_native_hwc8_1920x1088.plan` (`0` Shuffle/Reformat), and coarse-tiled `_convex` upsampler (16× fewer 3×3 flow loads).
- Cuts full motion CUDA graph by **`-1.126 ms/pair`** over Triton while strictly reducing MAE across all 25 unit cases.

### 4. 4-Band L2-Resident `FeatureNet` (`feature_l2_engine.cu`, `phaseB_feature.py`)
- Executes `Conv1 (phase16) → Conv2 → Conv3 (stride 2)` across 4 horizontal 136-row strips (`32.2 MiB < 48 MB L2`, zero halo recomputation on Conv2/3), followed by `Conv4 → Conv5 → Conv6` aliasing dead `scratch_a1` (`48.05 MiB` total workspace).
- Fuses all `LeakyReLU` activations (including negative `block2.2` slope `-0.01753`) into prologue/epilogue; hits `114–120.5 TFLOPS`.
- Cuts runtime **`2.200 → 1.352 ms` (`1.63×`)** with **`0.0` bitwise band-seam diff** and **`84.9 / 86.7 / 91.3 dB`** vs Stock FP32 (`+9.4 to +13.3 dB` over TRT).

### 5. 4-Band L2-Resident `MetricNet` (`sm89_conv3x3.cuh`, `metric_l2_engine.cu`, `phaseB_metric.py`)
- Splits `544×960` into 4 horizontal bands with exact shrinking halo (`RF = 5 px`: `L0 ±4 → L1 ±3 → L2 ±2 → L3 ±1 → L4 0`) for **bitwise `0.0` seam identity** vs full-frame 1-band execution.
- Ping-pong workspace fits cleanly in L2 (**`33.52 MiB < 48 MiB`**), reducing DRAM traffic from `~950 MB → ~19 MB`.
- `L1–L3` sustain **`120.1 TFLOPS`** (`88.2%` of RTX 4070 Ti GEMM ceiling); `L4` fuses `tanhf(x) * 10` into a 2-row `ldmatrix_x2` HMMA epilogue.
- Cuts runtime **`2.400 → 1.225 ms` (`1.96×`)** at **`75.42 dB`** vs Stock FP32 (`+4.98 dB` over TRT).

### 6. Projection & GridNet `up04/05/14/15` `IPluginV3` (`native_projection.cu`, `gridnet_up_plugin.cu/.cpp`, `phaseB_fusion_up.py`)
- Early L1 RGB gather runs before `gather_cl` evicts L2; head PReLU slopes are fused directly into the interleaved projection kernel.
- **3-Input Zero-Copy HWC8 `GridNetUpJoinedFused` `IPluginV3`** replaces `up04/05/14/15 + Add_11/13/15/17` without breaking TensorRT's HWC8 `Concat` elision:
  - Stage 1: `q`-aligned 2D-halo `ConvTranspose2d(4×4, s=2, p=1)` (`q_w = 3 - q`, zero ghost border rows, one-shot SMEM `LeakyReLU`).
  - Stage 2: 2D-halo `cp.async.cg` joined 3×3 conv (`122–127 TFLOPS`) with fused Bias + Skip + dual `out0`/`out1` `LeakyReLU`.
- Cuts GridNet runtime by **`-1.14 ms/pair`** with `0` S2 Reformats, `0` body tactic drift, and `+0.32 dB` higher PSNR over live TRT.

### 7. Fused GridNet Tail + Bilinear Resize + YUV420P8/P10 Output (`tail_yuv_fused.cu`, `phaseB_tail_yuv.py`)
- Replaces 33 TensorRT Tail kernels + `pack_native_yuv_mapped` with a 2-stage L2-resident SM89 pipeline:
  - **Stage 1**: loads 100% of composed interior weights (`24 KB`) permanently into SMEM, streams `F_in` vertically `1.000×` via a 2-row `cp.async.cg` ring, computes in-register FP32 `[0,1]` clamp + exact `align_corners=False` `1088→1080` bilinear stretch + limited-range BT.709, and overlaps coalesced 128-bit mapped-host `Y` writes with `8.29 MB` L2-resident FP16 `Cb/Cr`.
  - **Stage 2**: L2-resident 12-tap left-sited Lanczos3 / Bicubic H+V chroma subsampling with coalesced `STG.128` mapped-host `U`/`V` stores (`0.052 ms` 8-bit / `0.086 ms` 10-bit).
- Combined `S2 + S5` `fusion_phaseB_1920x1088.plan` shrinks GridNet from `89 → 32` layers (`-1.384 ms/pair` isolated) while boosting full GridNet 10-bit YUV PSNR by **`+1.70 dB`** (`67.87 vs 66.16 dB`).
