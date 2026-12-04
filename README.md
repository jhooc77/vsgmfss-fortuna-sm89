# vsgmfss-fortuna-sm89

**Pure SM89 CUDA Dynamic Any-Resolution (`480p–4K`, `4:3`, `16:9`, `21:9`, Portrait) Real-Time GMFSS Base (`2× / 3× / 4× & Arbitrary FPS`) for NVIDIA Ada Lovelace (`SM89`)**

A **100% Zero-TensorRT, Zero-Triton, Zero-CuPy** real-time GMFSS Base VapourSynth engine built on [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) and [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna), using the **100% unmodified original GMFSS Base checkpoints** (`flownet.pkl`, `feat_base.pkl`, `metric_base.pkl`, `fusionnet_base.pkl`).

In **`v3.1.0`**, **every single custom SM89 CUDA kernel is fully dynamic for ANY even resolution `>= 128×128`** (`640×480`, `854×480`, `1280×720`, `1440×1080`, `1920×800`, `1920×1080`, `1080×1920` portrait, `2560×1440`, `3840×2160` 4K, etc.) — matching Stock GMFSS Base `ceil64` geometry natively on GPU with **zero CPU pad/crop, zero RGB round-trip on compatible YUV420P8/P10, and zero 1080p regression** (`28.45–28.68 ms/pair`, faster than `v3.0.0`).

Every stage of inference — from packed YUV420P8/P10 upload through `GMFlow` (`encoder1` + Motion Transformer + FlashAttention-2 + Global/Local Flow + Convex Mask), `FeatureNet`, `MetricNet`, Dest-Pull Softsplat Projection, full `GridNet` Fusion, dynamic `ceil64 → (H, W)` 2D bilinear resize, and BT.709 YUV420P8/P10 mapped-host writeback — runs on **11 custom zero-spill SM89 CUDA & AVX2 native DLLs** (`232` GPU kernels) inside CUDA Graphs with instant startup and zero `.plan` compilation.

Compared directly against **Stock Upstream GMFSS Base FP16** (using compiled CUDA `projection.dll` softsplat on the exact same locked RTX 4070 Ti, matched frames, and matched packed-YUV10 I/O), this engine runs **`8.7×–11.5×` faster** across `480p`–`1440p` while simultaneously delivering **`+6.4 to +15.0 dB` higher 10-bit PSNR**, **`11.3×–21.7×` lower optical flow EPE**, and up to **`1.83 GB` lower VRAM**.

---

## Multi-Resolution Performance & Quality vs Stock Upstream GMFSS Base FP16

Measured on an undervolted **NVIDIA GeForce RTX 4070 Ti** locked at **`2505 MHz` core / `11251 MHz` memory** (`0.890 V`, `SwPowerCap = 0`, `91/91` hardware clock gates 100% in-band, CUDA hardware decode).
Real-time 1.0× input-pair budget for `24000/1001 fps` source = **`41.708 ms/pair`**.

> **Apples-to-Apples Baseline Note**: Upstream `vsgmfss_fortuna`'s original CuPy `softsplat.py` fails on CuPy 13 (`compile_with_cache` removed). To avoid inflating speedups with a slow PyTorch `scatter_add_` fallback (`~395 ms` at 1080p), Stock Upstream GMFSS Base FP16 is benchmarked with our compiled CUDA `projection.dll` forward softsplat, matched exact `(scene, frame_id)` pairs for PSNR/EPE deltas, and matched packed-YUV10 I/O.

### Dynamic Any-Resolution Throughput (`profile="native-kernel"`, `23.976 fps` source)

| Resolution | Native SM89 `2×` E2E (`47.95 fps` target) | Native `3×` / `4×` E2E | Native VRAM | vs Stock Upstream FP16 *(CUDA softsplat)* |
|---|---:|---:|---:|---|
| **`640×480` (4:3 SD)** | **`4.94 ms`** (**`404.7 fps`**, `8.44×` RT) | **`7.10 ms`** (`423 fps`) / **`9.34 ms`** (`429 fps`) | **`329 MB`** | Pure GPU `4.78 ms` (`2×` 1f) |
| **`854×480` (16:9 SD)** | **`6.35–6.39 ms`** (**`313–315 fps`**, `6.55×` RT) | **`9.32 ms`** (`322 fps`) / **`12.37 ms`** (`323 fps`) | **`437 MB`** | **`10.84×` E2E** (`69.31 ms` Stock), **`9.22×/9.65×` GPU**, `-334 MB` VRAM |
| **`1280×720` (720p HD)** | **`12.84–12.91 ms`** (**`155–156 fps`**, `3.24×` RT) | **`18.87 ms`** (`159 fps`) / **`24.96 ms`** (`160 fps`) | **`813 MB`** | **`8.66×` E2E** (`111.80 ms` Stock), **`7.31×/6.90×` GPU**, `-561 MB` VRAM |
| **`1920×800` (21:9 Scope)** | **`21.99 ms`** (**`90.9 fps`**, `1.90×` RT) | — | **`1,227 MB`** | Pure GPU `21.90 ms` (`2×` 1f) |
| **`1440×1080` (4:3 HD)** | **`22.48 ms`** (**`89.0 fps`**, `1.86×` RT) | — | **`1,227 MB`** | Pure GPU `22.38 ms` (`2×` 1f) |
| **`1920×1080` (1080p FHD)** | **`28.45–28.68 ms`** (**`69.7–70.3 fps`**, `1.46×` RT) | **`40.62–41.64 ms`** (`72–74 fps`) / **`53.89 ms`** | **`1,715 MB`** | **`11.00×` E2E** (`315.41 ms` Stock), **`10.65×` GPU** (`28.58–28.63 ms`) |
| **`2560×1440` (1440p QHD)** | **`59.12 ms`** (**`33.8 fps`**, `0.71×` RT) | — | **`2,779 MB`** | **`11.54×` E2E** (`682.22 ms` Stock), **`10.95×/10.28×` GPU**, **`-1.83 GB` VRAM** |
| **`3840×2160` (4K UHD)** | **Native Zero-Dep SM89 CUDA PASS** | Banded `0`-LSB seam | **`4,532 MB`** | Isolated GridNet+Tail **`77.03 dB`**, `IsoMaxY = 1` |

- **Multi-Factor Shared Reuse**: Motion (`GMFlow`), `FeatureNet`, and `MetricNet` run **once per source pair**; each additional output timestep only runs `Projection + GridNet + Tail YUV` via a 4-byte device `d_t` CUDA Graph update (`0` graph recompiles for `2×`, `3×`, `4×`, and arbitrary rational FPS like `23.976 → 60 fps`).
- **Simultaneous RTX Video Playback**: Sustained `47.95 fps` (`0` dropped frames) in **PotPlayer** alongside **NVIDIA RTX Video HDR** and **NVIDIA RTX Video Super Resolution (`1080p → 1440p`)** at `~1.71 GB` VRAM, with PotPlayer DirectShow source interval timing preserved across seeks and dropped input frames.

### Strictly Lossless Fidelity vs Strict Stock FP32 GMFSS Base (`allow_tf32=False`)

Every custom SM89 Tensor Core kernel uses **full-rate FP16→FP32 accumulation (`HMMA.16816.F32`)** with **zero FP16 partial accumulation (`0 HMMA16`)** and **zero FP8 (`0 QMMA`)**, plus FP32 InstanceNorm and FP32 flow/projection scaling:

| Resolution (vs Strict Stock FP32) | Native SM89 10-bit PSNR (Seq 1 / Seq 2) | Native Flow EPE | Isolated GridNet `IsoMaxY` / Seam | Matched Advantage vs Stock Upstream FP16 |
|---|---:|---:|---:|---|
| **`640×480`** *(16 pairs)* | **`75.34 / 73.06 dB`** | **`0.00028 px`** (`0 > 0.5`) | `1` / **`0`-LSB** | `0`-LSB Graph==Eager & `3×` seek |
| **`854×480`** *(16 pairs)* | **`74.92 / 72.47 dB`** | **`0.00046 px`** | `1` / **`0`-LSB** | **`+6.44 / +14.98 dB`** matched PSNR, **`12.16×` lower EPE** |
| **`1280×720`** *(16 pairs)* | **`75.40 / 70.65 dB`** | **`0.00170 px`** (`0 > 0.5`) | `1` / **`0`-LSB** | **`+7.49 / +13.25 dB`** matched PSNR, **`11.28×` lower EPE** |
| **`1920×800`** *(7 pairs)* | **`74.81 / 71.13 dB`** | **`0.00319 px`** (`0 > 0.5`) | `1` / **`0`-LSB** | `0`-LSB Graph==Eager & `3×` seek |
| **`1440×1080`** *(7 pairs)* | **`74.49 / 70.73 dB`** | **`0.00407 px`** | `1` / **`0`-LSB** | `0`-LSB Graph==Eager & `3×` seek |
| **`1920×1080`** *(92 pairs)* | **`75.49 / 72.72 dB`** | **`0.00293 px`** (`0/96.1M > 0.5`) | `1` / **`0`-LSB** | **`+11.22 / +13.30 dB`** PSNR, **`21.7×` lower EPE** (`107k → 0` outliers) |
| **`1080×1920` Portrait** *(16 pairs)* | **`74.77 / 70.36 dB`** | **`0.00739 px`** (`0 > 0.5`) | `1` / **`0`-LSB** | `0`-LSB Graph==Eager & `3×` seek (`W_L3 % 16 == 8`) |
| **`2560×1440`** *(7 pairs)* | **`74.80 / 70.92 dB`** | **`0.00524 px`** (`0 > 0.5`) | `1` / **`0`-LSB** | **`+10.30 / +13.56 dB`** matched PSNR, **`16.01×` lower EPE** |
| **`3840×2160` 4K** *(isolated)* | **`77.03 dB`** *(GridNet+Tail vs FP32)* | — | `1` / **`0`-LSB** | `capture → seam verify → 3× replay` `0`-LSB exact |

---

## Pure SM89 CUDA Architecture (Zero TensorRT · Zero Triton · Zero CuPy)

All 11 native DLLs pass automated `nvcc -Xptxas -v` and `cuobjdump --dump-sass` static verification with **`0 B` stack/local spill, `0 LDL/STL`, `0 HMMA16`, `0 QMMA`, `0 sm75_xmma`, and `0` hot-loop `CALL`** across all `232` active GPU kernels:

| Pipeline Stage | Native DLL | Key Dynamic SM89 Design | Steady-State Cost (`720p` / `1080p`) |
|---|---|---|---:|
| **YUV Upload + `GMFlow` Encoder (`encoder1`)** | `encoder_l2_engine.dll` *(35 kernels)* | Dynamic `(H, W) → ceil64` GPU 2D bilinear (plus exact 1080p & 1D-Y fast paths) + bounded reflection; fused Chan-Welford + FP32 prologue `InstanceNorm2d+ReLU` + 3-CTA/SM `BK=32` 2D-Halo | **`1.24 ms`** (1080p) |
| **`FeatureNet`** | `feature_l2_engine.dll` *(8 kernels)* | Dynamic L2-budgeted multi-band engine (`BK=32` 3-CTA/SM 2D-Halo `126.4 TFLOPS` + stride-2 IGEMM + dynamic `Conv1`), **`0.0` bitwise band-seam** | **`1.24 ms`** (1080p) |
| **Motion Attention & Transformer + Flow Refinement** | `cuda_fa2.dll` *(22 kernels)* + `motion_sm89.dll` *(27 kernels)* | Packed shifted sub-windows, SM89 FA2 with dedicated single-pointer in-place cross kernels for small fine windows (`<= 384`), `BM=128` 2M/warp `0`-barrier Fine FFN (`128.2 TFLOPS`), Global/Local Prop + Convex4× | **`12.40 ms`** (1080p) |
| **`MetricNet`** | `metric_l2_engine.dll` *(8 kernels)* | Dynamic shrinking-halo (`RF=5`) L2-resident bands, 3-CTA/SM double-buffered A + 1-shot SMEM PReLU (`123.7 TFLOPS`), fused `tanh*10` | **`1.16 ms`** (1080p) |
| **Dest-Pull Projection + Full `GridNet` + Tail YUV** | `native_projection*.dll` *(71)* + `gridnet_l2_engine.dll` *(21)* + `tail_yuv_fused.dll` *(16)* | Dynamic FP32 `projection_scales_t_dt_hw` (aligned + scalar-safe views), versioned GridNet v2 ABI (`136 B` workspace handshake), 4-CTA/SM `BK=32` Direct + Winograd `X00` accuracy lock + Dual-Stream CUDA-Graph DAG + dynamic 2D bilinear `ceil64 → (H, W)` BT.709 mapped-host YUV420P8/P10 | **`12.41–12.50 ms/t`** (1080p) |
| **Host Unpack & Non-SM89 / Odd-Dim Fallback** | `plane_copy.dll` (AVX2) + `projection.dll` *(24)* | Cached AVX2 plane unpack, `weights_only=True` across all checkpoints, consistent Zero-TRT `PyTorchGMFSSBase` fallback with pure-PyTorch CUDA softsplat on non-SM89 GPUs (SM86/SM80/etc.) | **Zero host gap** |

For kernel internals, dynamic `ceil64` geometry, AD104 silicon physics, and complete benchmarks, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Requirements

- **GPU**: NVIDIA Ada Lovelace (`SM89`, RTX 40-series: RTX 4060 / 4070 / 4070 Ti / 4080 / 4090) for full native SM89 CUDA Graphs; other CUDA GPUs (e.g. Ampere SM86/SM80) automatically fall back to pure-PyTorch CUDA `PyTorchGMFSSBase` with zero TensorRT/Triton/CuPy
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

Point PotPlayer's VapourSynth filter to [`examples/gmfss-base-kernel.vpy`](examples/gmfss-base-kernel.vpy) — works automatically for **any resolution** (`480p`, `720p`, `1080p`, `1440p`, `4K`, `4:3`, `21:9`, portrait):

```python
from vsgmfss_fortuna.realtime.player import desktop_clip

# Default: 2x (23.976 -> 47.952 fps) at ANY even resolution >= 128x128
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
