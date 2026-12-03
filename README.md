# vsgmfss-fortuna-sm89

**Pure SM89 CUDA Real-Time GMFSS Base (`1080p 2× / 3× / 4× & Arbitrary FPS`) for NVIDIA Ada Lovelace (`SM89`)**

A **100% Zero-TensorRT, Zero-Triton, Zero-CuPy** real-time GMFSS Base VapourSynth engine built on [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) and [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna), using the **100% unmodified original GMFSS Base checkpoints** (`flownet.pkl`, `feat_base.pkl`, `metric_base.pkl`, `fusionnet_base.pkl`).

Every single stage of 1080p inference — from packed YUV420P8/P10 upload through `GMFlow` (`encoder1` + Motion Transformer + FlashAttention-2 + Global/Local Flow + Convex Mask), `FeatureNet`, `MetricNet`, Dest-Pull Softsplat Projection, full `GridNet` Fusion, `1088→1080` bilinear resize, and BT.709 YUV420P8/P10 mapped-host writeback — runs on **11 custom zero-spill SM89 CUDA & AVX2 native DLLs** inside CUDA Graphs (`~1.71 GB` VRAM, instant startup, zero `.plan` engine compilation).

Compared directly against **Stock Upstream GMFSS Base FP16** (with compiled CUDA softsplat on the same locked RTX 4070 Ti), this engine runs **`10.5×–10.8×` faster** while simultaneously achieving **`+11.2 to +13.3 dB` higher 10-bit PSNR** and **`21.7×` lower optical flow EPE** (`0` vectors `> 0.5 px` vs `107,200` in Stock FP16) against strict Stock FP32 GMFSS Base.

---

## Performance & Quality vs Stock Upstream GMFSS Base FP16

Measured on an undervolted **NVIDIA GeForce RTX 4070 Ti** locked at **`2505 MHz` core / `11251 MHz` memory** (`0.890 V`, `SwPowerCap = 0`, CUDA hardware decode).
Real-time 1.0× input-pair budget for `24000/1001 fps` source = **`41.708 ms/pair`**.

> **Apples-to-Apples Baseline Note**: Upstream `vsgmfss_fortuna`'s original CuPy `softsplat.py` fails on CuPy 13 (`compile_with_cache` removed). To avoid inflating speedups with a slow PyTorch `scatter_add_` fallback (`~395 ms`), Stock Upstream GMFSS Base FP16 below is benchmarked with our compiled CUDA `projection.dll` forward softsplat (exact CUDA warp equivalence).

### Throughput (`profile="native-kernel"`, 1080p `23.976 fps` source)

| 1080p Benchmark | Stock Upstream GMFSS Base FP16 *(CUDA softsplat)* | **SM89 Pure CUDA Engine (`v3.0`)** | Speedup vs Stock FP16 | Output Rate / Real-Time |
|---|---:|---:|---:|---|
| **Pure GPU `2×`** *(0-cut `cudaEvent`, 2-scene mean)* | `305.00 ms/pair` *(1f-cached `298.68 ms`)* | **`28.96 ms/pair`** *(p50 `28.63 ms`)* | **`10.53×`** *(10.31× vs 1f)* | **`1.441×` RT** (`47.95 fps` target) |
| **End-to-End `2×` — Low-Cut Continuous** | `315.41 ms/pair` (`6.3 fps`) | **`29.01 ms/pair`** *(post-hardening `29.18 ms`)* | **`10.81–10.87×`** | **`68.5–68.9 fps` (`1.43–1.44×` RT)** |
| **End-to-End `2×` — Mixed-Cut Continuous** | — | **`28.32 ms/pair`** | — | **`70.6 fps` (`1.473×` RT)** |
| **End-to-End `3×` (`71.93 fps` target)** | — | **`40.62–41.02 ms`** *(mixed)* / **`41.64 ms`** *(low-cut quiet)* | — | **`72.0–73.9 fps` (`1.002–1.027×` RT)** |
| **End-to-End `4×` (`95.90 fps` target)** | — | **`53.89–54.53 ms/pair`** *(Pure GPU `54.17–54.48 ms`)* | — | **`73.4–74.2 fps`** *(throughput; `<1×` of 96fps on 4070 Ti)* |

- **Multi-Factor Shared Reuse**: Motion (`GMFlow`), `FeatureNet`, and `MetricNet` run **once per source pair** (`prep 2.73 ms` + `shared 13.28 ms`), and each additional output timestep costs only **`12.55–12.64 ms/t`** via dynamic device-side `d_t` CUDA Graph replay (`0` graph recompiles for arbitrary rational FPS like `23.976 → 60 fps`).
- **Simultaneous RTX Video Playback**: Sustained `47.95 fps` (`0` dropped frames) in **PotPlayer** alongside **NVIDIA RTX Video HDR** and **NVIDIA RTX Video Super Resolution (`1080p → 1440p`)** at `~1.71 GB` VRAM.

### Strictly Lossless Fidelity vs Stock FP32 GMFSS Base (`allow_tf32=False`)

Every custom SM89 Tensor Core kernel uses **full-rate FP16→FP32 accumulation (`HMMA.16816.F32`)** with **zero FP16 partial accumulation (`0 HMMA16`)** and **zero FP8 (`0 QMMA`)**, plus FP32 InstanceNorm and FP32 flow/projection scaling:

| Held-Out 1080p Validation (vs Strict Stock FP32) | Stock Upstream GMFSS Base FP16 | **SM89 Pure CUDA Engine (`v3.0`)** | Improvement |
|---|---:|---:|---|
| **Sequence 1 (46 pairs, 10-bit YUV PSNR)** | `64.27 dB` *(worst `60.15`, `maxY = 112`)* | **`75.49 dB`** *(worst `74.78`, `maxY = 12`)* | **`+11.22 dB`** (`maxY` `9.3×` lower, `49/49` bit-exact endpoints) |
| **Sequence 2 (46 pairs, 10-bit YUV PSNR)** | `59.41 dB` *(worst `53.15`, `maxY = 419`)* | **`72.72 dB`** *(worst `69.04`, `maxY = 65`)* | **`+13.30 dB`** (`maxY` `6.4×` lower, `49/49` bit-exact endpoints) |
| **Isolated GridNet (16 pairs vs FP32)** | — | **Seq 1 `77.26 dB` / Seq 2 `75.80 dB`** | **`IsoMaxY = 1` on all 16 pairs**, **`0`-LSB band seam** |
| **Multi-Factor `t ∈ {1/3, 2/3, 1/4, 3/4}` (368 frames)** | — | **Seq 1 `75.34–75.43 dB` / Seq 2 `72.07–72.55 dB`** | **`0`-LSB** Graph==Eager, **`0`-LSB** `3×` out-of-order seek |
| **Optical Flow EPE (`96,092,160` vectors, all 92 pairs)** | `0.063641 px` *(`107,200` vectors `> 0.5 px`, max `5.83 px`)* | **`0.002934 px`** *(**`0` vectors `> 0.5 px`**, max `0.291 px`)* | **`21.7×` lower EPE** (`16.5×` lower on 7 high-motion frames) |

---

## Pure SM89 CUDA Architecture (Zero TensorRT · Zero Triton · Zero CuPy)

All 11 native DLLs pass automated `nvcc -Xptxas -v` and `cuobjdump --dump-sass` static verification with **`0 B` stack/local spill, `0 LDL/STL`, `0 HMMA16`, `0 QMMA`, `0 sm75_xmma`, and `0` hot-loop `CALL`**.

| Pipeline Stage | Native DLL | Key SM89 Design | Steady-State Cost (1080p) |
|---|---|---|---:|
| **YUV Upload + `GMFlow` Encoder (`encoder1`)** | `encoder_l2_engine.dll` *(23 kernels)* | Zero-Triton YUV420P8/P10 → phase-16 HWC8 + normalized NHWC (`0.052 ms`); fused epilogue Chan-Welford stats + cancellation-safe FP32 prologue `InstanceNorm2d+ReLU` + 3-CTA/SM `BK=32` 2D-Halo | **`1.24 ms`** (`0.052` YUV + `1.186` Enc1) |
| **`FeatureNet`** | `feature_l2_engine.dll` *(6 kernels)* | 4-band L2-resident (`48.05 MiB` workspace), `BK=32` 3-CTA/SM 2D-Halo (`126.4 TFLOPS`) + contiguous stride-2 IGEMM, **`0.0` bitwise band-seam**, `84.3–87.0 dB` vs FP32 | **`1.24 ms`** |
| **Motion Attention & Transformer + Flow Refinement** | `cuda_fa2.dll` *(18 kernels)* + `motion_sm89.dll` *(27 kernels)* | Packed shifted sub-windows (zero `-100` masked FLOPs), `64×64` & `32×64` SM89 FA2 (`LDG.E.128.CONSTANT` weights, inline NR `rcp/rsqrt`), `BM=128` 2M/warp `0`-barrier Fine FFN (`127–128.2 TFLOPS`), `BM=128` 16w/SM Global Prop, direct-LDG Mask 3×3 + fused 1×1+Convex4× | **`12.40 ms`** (`0.23` 1f-state + `12.16` pair flow) |
| **`MetricNet`** | `metric_l2_engine.dll` *(8 kernels)* | 3-band shrinking-halo (`RF=5`) L2-resident (`44.3 MiB < 48 MB L2`), 3-CTA/SM double-buffered A + 1-shot SMEM PReLU (`123.7 TFLOPS`), fused `tanh*10` | **`1.16 ms`** |
| **Dest-Pull Softsplat Projection + Full `GridNet` + Tail YUV** | `native_projection*.dll` + `gridnet_l2_engine.dll` *(21 kernels)* + `tail_yuv_fused.dll` *(10 kernels)* | FP32 `projection_scales_t_dt` (`d_t` dynamic timestep), 8-lane dual-dir CSR gather, 4-CTA/SM `BK=32` Direct + polyphase stride-2 + Winograd `F(2×2)` `X00` accuracy lock + Dual-Stream CUDA-Graph DAG + L2-chained 2-stage Tail (`1088→1080` bilinear + BT.709 + coalesced `STG.128` mapped-host YUV420P8/P10) | **`12.57–12.64 ms/t`** |
| **Host Unpack & `>1080p` Fallback** | `plane_copy.dll` (AVX2) + `projection.dll` | Cached AVX2 plane unpack (`0.15 ms`), `weights_only=True` across all checkpoints, Zero-Triton/Zero-CuPy CUDA `PyTorchGMFSSBase` for `>1920×1080` clips | **Zero host gap** |

For kernel internals, AD104 physics findings (why Direct 4-CTA SM89 beats Winograd and FP8 on RTX 4070 Ti), and full measurements, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Requirements

- **GPU**: NVIDIA Ada Lovelace (`SM89`, RTX 40-series: RTX 4060 / 4070 / 4070 Ti / 4080 / 4090)
- **OS**: Windows 10 / 11 x64
- **Runtime** *(Zero TensorRT, Zero Triton, Zero CuPy, Zero ONNX required!)*:
  - Python 3.10–3.13, PyTorch (CUDA 12.x / 13.x), `numpy`
  - VapourSynth R65+ & PotPlayer (with VapourSynth filter)
- **Building DLLs from source** *(optional if using prebuilt DLLs from Releases)*:
  - CUDA Toolkit 12.4+ / 13.0 (`nvcc`)
  - Visual Studio 2022 Build Tools (`cl.exe`, x64 Native Tools)

---

## Quickstart (Zero `.plan` Engine Build Needed!)

### 1. Install Package & Original Model Weights

```powershell
git clone https://github.com/jhooc77/vsgmfss-fortuna-sm89.git
cd vsgmfss-fortuna-sm89
pip install --no-deps -e .
```

Place the **original unmodified GMFSS Base checkpoints** from [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) / [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna) into `vsgmfss_fortuna/models/`:

```text
vsgmfss_fortuna/models/
├── flownet.pkl
├── feat_base.pkl
├── metric_base.pkl
└── fusionnet_base.pkl
```

### 2. Build (or Extract) the 11 Native SM89 DLLs

- **Build from source** (run inside **x64 Native Tools Command Prompt for VS 2022** — no TensorRT headers needed!):
  ```powershell
  .\scripts\build_dlls.ps1
  ```
- **Or extract prebuilt Windows SM89 DLLs** from Releases (`vsgmfss-fortuna-sm89-win64-dlls.zip`) directly into `vsgmfss_fortuna/realtime/`.

### 3. PotPlayer + VapourSynth Setup

Point PotPlayer's VapourSynth filter to [`examples/gmfss-base-kernel.vpy`](examples/gmfss-base-kernel.vpy):

```python
from vsgmfss_fortuna.realtime.player import desktop_clip

# Default: 2x (23.976 -> 47.952 fps)
desktop_clip(VpsFilterSource, profile="native-kernel").set_output()

# Optional multi-factor / arbitrary FPS:
# desktop_clip(VpsFilterSource, profile="native-kernel", factor_num=3).set_output()          # 3x (71.93 fps)
# desktop_clip(VpsFilterSource, profile="native-kernel", factor_num=4).set_output()          # 4x (95.90 fps)
# desktop_clip(VpsFilterSource, profile="native-kernel", fps_num=60, fps_den=1).set_output() # 60 fps rational
```

Healthy PotPlayer `Tab` OSD indicators for `23.976 → 47.952 fps` playback:
- `Output FPS`: **`-> 47.95`**
- `Queue`: **`5–6`** steady
- `Jitter`: **`0–2 ms`**
- `Dropped`: **`0`**, `Sync Diff`: **`0`**

---

## Credits & License

- Built on [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) (MIT License) and [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna).
- Released under the [MIT License](LICENSE).
