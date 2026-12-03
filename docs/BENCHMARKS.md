# Verified Benchmarks & Fidelity Audit

All measurements were gated by read-only `NVML` hardware telemetry on an undervolted **NVIDIA GeForce RTX 4070 Ti (`SM89`, 60 SMs, 48 MB L2)**:
- **Clocks**: `0.890 V @ 2505 MHz` core (`100%` locked), `+1000 MHz` memory (`11251 MHz` CUDA P2, `100%` locked)
- **Throttle Gate**: `SwPowerCap = 0` across all timed legs (`HW-PASS` 100%)
- **Runtime**: Pure SM89 CUDA (`v3.0.0`, **0 TensorRT `.plan` files, 0 Triton kernels, 0 CuPy**), VapourSynth `profile="native-kernel"`, `mapped_output_verified = True`, `graph_fallback_count = 0`, peak steady-state VRAM **`~1.71 GB`**

---

## 1. Speed vs Stock Upstream GMFSS Base FP16 (`1080p 23.976 fps`, Locked `2505/11251 MHz`)

Real-time 1.0× input-pair budget = **`41.7083 ms/pair`**.

> **Honest Baseline Methodology**: Upstream `vsgmfss_fortuna.softsplat` fails on CuPy 13 (`compile_with_cache` removed). Rather than comparing against a slow PyTorch `scatter_add_` fallback (`394.96 ms` GPU / `384.23 ms` E2E), Stock Upstream GMFSS Base FP16 below is evaluated using our compiled CUDA `projection.dll` forward softsplat for true CUDA-to-CUDA parity.

| 1080p Benchmark | Stock Upstream FP16 *(CUDA softsplat)* | **SM89 Pure CUDA (`v3.0`)** | Speedup vs Stock FP16 | Output FPS / RT Factor |
|---|---:|---:|---:|---|
| **Pure GPU `2×` — Seq 1 (`cudaEvent`)** | `304.18 ms` *(1f: `297.43 ms`)* | **`28.95 ms`** *(p50 `28.61 ms`)* | **`10.51×`** | `1.441×` RT (`47.95 fps` target) |
| **Pure GPU `2×` — Seq 2 (`cudaEvent`)** | `305.81 ms` *(1f: `299.93 ms`)* | **`28.96 ms`** *(p50 `28.65 ms`)* | **`10.56×`** | `1.440×` RT (`47.95 fps` target) |
| **End-to-End `2×` — Low-Cut Continuous** | `315.41 ms` (`6.3 fps`) | **`29.01 ms`** *(post-hardening `29.18 ms`)* | **`10.81–10.87×`** | **`68.5–68.9 fps` (`1.43–1.44×` RT)** |
| **End-to-End `2×` — Mixed-Cut Continuous** | — | **`28.32 ms`** | — | **`70.6 fps` (`1.473×` RT)** |
| **Pure GPU `3×` (`71.93 fps` target)** | — | **`41.58–41.64 ms`** *(Seq 1)* / **`41.74 ms`** *(Seq 2 p50 `41.64`)* | — | `~1.00×` RT (`prep 2.73 + sh 13.28 + 2×12.60`) |
| **End-to-End `3×` — Mixed-Cut Continuous** | — | **`40.62–41.02 ms`** | — | **`73.1–73.9 fps` (`1.017–1.027×` RT)** |
| **End-to-End `3×` — Low-Cut Continuous *(quiet host)*** | — | **`41.64 ms`** *(p50 `41.55 ms`)* | — | **`72.05 fps` (`1.002×` RT)** |
| **Pure GPU `4×` (`95.90 fps` target)** | — | **`54.17–54.48 ms`** | — | Throughput (`0.77×` of 96fps; `syn/t = 12.55–12.64 ms`) |
| **End-to-End `4×` (Low-Cut / Mixed-Cut)** | — | **`54.53 / 53.89 ms`** | — | **`73.4 / 74.2 fps`** *(below 96fps RT on 4070 Ti)* |

- **PotPlayer Real-World Playback**: Sustained `47.95 fps` (`0` dropped frames, `0–2 ms` jitter) in PotPlayer (`Built-in D3D11 Video Renderer`, `CopyBack D3D11 DXVA`) simultaneously running **NVIDIA RTX Video HDR** and **NVIDIA RTX Video Super Resolution (`1080p → 1440p`)**.

---

## 2. Held-Out 92-Pair Quality Gate (10-bit Weighted YUV420P PSNR vs Stock FP32)

Evaluated against strict Stock PyTorch FP32 GMFSS Base (`allow_tf32=False`), weighted `4:1:1` (`Y:U:V`) limited-range 10-bit BT.709:

| Held-Out 1080p Dataset (`t = 0.5`) | Stock Upstream FP16 | **SM89 Pure CUDA (`v3.0`)** | Mean Gain vs Stock FP16 | Worst-Frame PSNR | Max 10-bit YUV Err | Bit-Exact Endpoints |
|---|---:|---:|---:|---:|---:|---:|
| **Sequence 1** (46 pairs) | `64.270 dB` *(worst `60.15`)* | **`75.488 dB`** | **`+11.218 dB`** | **`74.783 dB`** | **`[12, 2, 3]`** *(Stock `[112, 12, 9]`)* | `49/49` |
| **Sequence 2** (46 pairs) | `59.412 dB` *(worst `53.15`)* | **`72.716 dB`** | **`+13.303 dB`** | **`69.040 dB`** | **`[65, 4, 6]`** *(Stock `[419, 22, 26]`)* | `49/49` |

### Isolated GridNet & Band-Seam Parity (16 Pairs vs Exact GPU FP32 Oracle)
- **Sequence 1 (8 pairs)**: **`77.26 dB`** (`IsoMaxY = 1`, `MaxU = 1`, `MaxV = 1` on all 8 pairs)
- **Sequence 2 (8 pairs)**: **`75.80 dB`** (`IsoMaxY = 1`, `MaxU = 1`, `MaxV = 1` on all 8 pairs)
- **Banded vs Unbanded Seam Parity**: **`0` LSB** exact bitwise match (both 8-bit and 10-bit YUV420P)

### Multi-Factor Arbitrary-`t` Fidelity (All 92 Pairs × 4 Fractional Timesteps = 368 Frames)

| Dataset (46 pairs each) | `t = 1/3` | `t = 2/3` | `t = 1/4` | `t = 3/4` | Graph==Eager / Cross-`t` Leak / `3×` Seek |
|---|---:|---:|---:|---:|---|
| **Sequence 1** | **`75.43 dB`** | **`75.42 dB`** | **`75.37 dB`** | **`75.34 dB`** | **`0` LSB / `0` LSB / `0` LSB bit-exact** |
| **Sequence 2** | **`72.46 dB`** | **`72.55 dB`** | **`72.07 dB`** | **`72.12 dB`** | **`0` LSB / `0` LSB / `0` LSB bit-exact** |

---

## 3. Optical Flow EPE vs Strict Stock FP32 `GMFlow` (`allow_tf32=False`)

| Evaluation Set | Total Vectors | Stock Upstream FP16 EPE | **SM89 Pure CUDA (`v3.0`) EPE** | Reduction |
|---|---:|---:|---:|---:|
| **All 92 Held-Out Pairs** | `96,092,160` | `0.063641 px` (`max 5.833 px`, **`107,200` > `0.5 px`**) | **`0.002934 px`** (`max 0.2905 px`, **`0` > `0.5 px`**) | **`21.7×` lower** |
| **7 Active-Motion Pairs** | `7,311,360` | `0.065275 px` (`max 5.833 px`, **`11,047` > `0.5 px`**) | **`0.003948 px`** (`max 0.1732 px`, **`0` > `0.5 px`**) | **`16.5×` lower** |

---

## 4. Per-Stage Latency & Static SASS Audit (`2505 / 11251 MHz`)

| Stage / Native DLL | Steady-State Latency | Peak Compute | Kernels | Stack / Local Spill | `LDL/STL` / `HMMA16` / `QMMA` |
|---|---:|---:|---:|---:|---:|
| **YUV Upload + `encoder1`** (`encoder_l2_engine.dll`) | **`1.238 ms`** (`0.052` + `1.186`) | — | 23 | `0 B` | `0 / 0 / 0` |
| **`FeatureNet`** (`feature_l2_engine.dll`) | **`1.244 ms`** | `126.4 TFLOPS` | 6 | `0 B` | `0 / 0 / 0` |
| **Motion FA2 + FFN + Flow** (`cuda_fa2.dll` + `motion_sm89.dll`) | **`12.392 ms`** (`0.233` + `12.159`) | `128.2 TFLOPS` | 18 + 27 | `0 B` | `0 / 0 / 0` |
| **`MetricNet`** (`metric_l2_engine.dll`) | **`1.162 ms`** | `123.7 TFLOPS` | 8 | `0 B` | `0 / 0 / 0` |
| **Projection + `GridNet` + Tail YUV** (`native_projection*.dll`, `gridnet_l2_engine.dll`, `tail_yuv_fused.dll`) | **`12.57–12.64 ms/t`** | `126.7 TFLOPS` | 36 + 21 + 10 | `0 B` | `0 / 0 / 0` |
| **AVX2 Host Plane Unpack** (`plane_copy.dll`) | **`0.151 ms`** *(overlapped)* | AVX2 | — | — | — |
| **Total 1080p `2×` Pair (Pure GPU)** | **`28.96 ms`** *(p50 `28.63 ms`)* | **~80–83% of 153.9 TF ceiling** | **149** | **`0 B`** | **`0 / 0 / 0`** |

---

## 5. Dependency-Independence & Safety Verification

- **Zero-Dependency Subprocess Gate**: Verified in fresh Python processes with `tensorrt`, `triton`, and `cupy` blocked via `sys.meta_path` from startup through rendering 1080p `YUV420P10`, 1080p `YUV420P8`, and `2048×1152` `>1080p` fallback frames (`0` blocked imports, `mapped_output_verified = True`, `graph_fallback_count = 0`).
- **Checkpoint Security**: Automated AST scan verifies `weights_only=True` across all state-dict `torch.load` calls in the package (`0` unsafe loads), plus per-key tensor shape schema validation and post-cast FP16 finiteness guards rejecting NaN/Inf/overflow checkpoints.
