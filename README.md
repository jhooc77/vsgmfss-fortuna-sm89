# vsgmfss-fortuna-sm89

**Lossless 1080p 2× Real-Time GMFSS Base (`23.976 → 47.952 fps`) for NVIDIA Ada Lovelace (`SM89`)**

A hybrid **Custom SM89 CUDA + TensorRT `IPluginV3`** real-time engine built on [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) and [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna), using the **100% unmodified original GMFSS Base checkpoints** (`flownet.pkl`, `feat_base.pkl`, `metric_base.pkl`, `fusionnet_base.pkl`).

Designed to sustain full-resolution 1080p 2× **GMFSS Base** anime frame interpolation in **PotPlayer + VapourSynth** simultaneously with **NVIDIA RTX Video HDR** and **NVIDIA RTX Video Super Resolution (1080p → 1440p)** on an undervolted **RTX 4070 Ti (`0.890 V @ 2505 MHz`, ~213 W)** — while achieving **higher numerical fidelity (`+1.69 to +2.28 dB` PSNR vs Stock FP32)** than TensorRT FP16.

---

## Performance & Quality Highlights

Measured on **RTX 4070 Ti** locked at **`2505 MHz` core / `11251 MHz` memory** (`SwPowerCap = 0`, `~213 W`, CUDA hardware decode).
Real-time 1.0× budget for `24000/1001 → 48000/1001 fps` = **`41.708 ms/pair`** (`1.1×` target = `37.917 ms/pair`).

### Throughput (`profile="native-kernel"`)

| 1080p Benchmark | Prior Native TRT+Triton | **SM89 Hybrid Engine** | Speedup | Real-Time Factor |
|---|---:|---:|---:|---:|
| **Low-Cut Continuous Clip** *(0-cut live)* | `39.52 ms/pair` (`1.055×`) | **`33.30 ms/pair`** *(p99 `34.95 ms`)* | **`-6.22 ms/pair`** | **`1.252×`** |
| **Mixed-Cut Continuous Clip** *(480 pairs)* | `38.18 ms/pair` (`1.093×`) | **`32.12 ms/pair`** | **`-6.06 ms/pair`** | **`1.298×`** |
| **Pure GPU CUDA Graph** *(0-cut `cudaEvent`)* | `37.64–37.77 ms/pair` | **`32.84–32.95 ms/pair`** | **`-4.82 ms/pair`** | **`1.266–1.270×`** |

### Strictly Lossless Fidelity vs Stock FP32 GMFSS Base

No resolution downscaling, no motion-block shrinking, no precision degradation, and no static-frame compute skipping. All 92 held-out interpolated frames improved over the prior TensorRT FP16 pipeline:

| Held-Out 1080p Validation (10-bit Weighted YUV420P PSNR vs Stock FP32) | Prior Native TRT+Triton | **SM89 Hybrid Engine** | Gain | Worst-Frame Gain | Original Endpoints |
|---|---:|---:|---:|---:|---:|
| **Sequence 1** (46 interpolated pairs) | `69.17 dB` | **`71.45 dB`** | **`+2.28 dB`** | **`+1.85 dB`** | `49/49` bit-exact |
| **Sequence 2** (46 interpolated pairs) | `66.68 dB` | **`68.37 dB`** | **`+1.69 dB`** | **`+0.70 dB`** | `49/49` bit-exact |
| **Optical Flow EPE vs Stock FP32 `GMFlow`** (7.31M vectors) | `max 0.371 px` | **`max 0.200 px`** | **`0` vectors > `0.5 px`** | **`7/7` frames strictly better** | — |

---

## Hybrid Pipeline Architecture

TensorRT retains the large GridNet backbone and 2-layer upsampler mask, while custom **zero-spill (`0 B` local/stack, `0 LDL/STL`, `0 HMMA16`) SM89 CUDA kernels and TensorRT `IPluginV3` plugins** eliminate L2 thrashing, layout `Reformat` passes, legacy `sm75_xmma` fallbacks, and Triton register spills — using full-rate FP16→FP32 HMMA accumulation throughout.

| Pipeline Stage | Engine | Core Optimizations | Isolated Speedup | Fidelity vs Stock FP32 |
|---|---|---|---:|---|
| **GMFlow Encoder (`encoder1`)** | TensorRT + `IPluginV3` (`encoder_in_plugin.dll`) | HWC8 2D-halo FP32-acc `Conv3x3` + shifted Chan-Welford FP32 `InstanceNorm2d` + drop redundant `trident_conv/Conv_1`; Reformats `31 → 1` | **`2.05 → 1.34 ms`** (`1.53×`) | **`74.4–75.4 dB`** (`+6.0~6.3 dB` over TRT) |
| **Motion Attention** | Custom SM89 CUDA (`cuda_fa2.dll`) | Contiguous packed shifted sub-windows (zero masked `-100` math) + `cp.async.cg` / `ldmatrix` / FP32-acc FA2 (`64×64` Fine + `32×64` 12w/SM Coarse) | **`-1.13 ms`** *(over Triton)* | `1.18–1.30×` lower MAE than Triton |
| **Upsample Mask & Flow** | TensorRT + Triton (`mask_native_hwc8`) | 136ch→144ch HWC8 2-layer TRT plan (`0` Shuffle/Reformat) + folded `W_k` local propagation + coarse-tiled convex upsampler | **`-0.25 ms`** | Bit-exact / higher precision |
| **`FeatureNet`** | Custom SM89 CUDA (`feature_l2_engine.dll`) | 6-conv 4-band L2-resident engine (`48.05 MiB` aliased workspace), fused prologue/epilogue `LeakyReLU`, `114–120.5 TFLOPS` | **`2.20 → 1.35 ms`** (`1.63×`) | **`84.9–91.3 dB`** (`+9.4~13.3 dB` over TRT) |
| **`MetricNet`** | Custom SM89 CUDA (`metric_l2_engine.dll`) | 4-band shrinking-halo (`RF=5`) L2-resident engine (`33.5 MiB < 48 MB L2`, `950 → 19 MB` DRAM), `120.1 TFLOPS`, fused `tanh*10` | **`2.40 → 1.22 ms`** (`1.96×`) | **`75.42 dB`** (`+4.98 dB` over TRT) |
| **GridNet Fusion (`up04/05/14/15`)** | TensorRT + `IPluginV3` (`gridnet_up_plugin.dll`) | Zero-copy 3-input HWC8 fused `ConvTranspose + LeakyReLU + Add/joinedConv + Skip` (`0` extra Reformats, `0` body tactic drift) | **`15.58 → 14.43 ms`** (`-1.14 ms`) | **`+0.32 dB`** over TRT GridNet |
| **GridNet Tail + YUV Output** | Custom SM89 CUDA (`tail_yuv_fused.dll`) | Replaces 33-kernel TRT Tail + YUV pack with 2-stage L2-resident permanent-SMEM-W kernel + `1088→1080` bilinear + BT.709 + coalesced 128-bit mapped-host YUV420P8/P10 | **`0.86 → 0.38 ms`** (`2.28×`) | **`80.60 dB`** (`+1.70 dB` full GridNet) |
| **Host/I/O & Projection** | CUDA + AVX2 (`native_projection*.dll`, `plane_copy.dll`) | Early L1 RGB gather, fused endpoint RGB/resize/normalize, high-priority CUDA stream, flash-cut skip, cached AVX2 plane unpack | **Zero host gap** | Bit-exact |

For kernel internals and full measurements, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Requirements

- **GPU**: NVIDIA Ada Lovelace (`SM89`, RTX 40-series: RTX 4060 / 4070 / 4070 Ti / 4080 / 4090)
- **OS**: Windows 10 / 11 x64
- **Runtime**:
  - Python 3.10–3.13, PyTorch (CUDA 12.x / 13.x), `triton-windows`, `onnx`, `numpy`
  - TensorRT 10.x (tested on `10.14.1.48`)
  - VapourSynth R65+ & PotPlayer (with VapourSynth filter)
- **Building DLLs from source** *(optional if using prebuilt DLLs from Releases)*:
  - CUDA Toolkit 12.4+ / 13.0 (`nvcc`)
  - Visual Studio 2022 Build Tools (`cl.exe`, x64 Native Tools)
  - TensorRT 10.x headers (`NvInferRuntime.h`; zero link dependency on `nvinfer_10.lib`)

---

## Quickstart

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

### 2. Build (or Extract) Native SM89 DLLs

- **Build from source** (run inside **x64 Native Tools Command Prompt for VS 2022**):
  ```powershell
  .\scripts\build_dlls.ps1 -TensorRTInclude "C:\path\to\TensorRT\include"
  ```
- **Or extract prebuilt Windows SM89 DLLs** from Releases (`vsgmfss-fortuna-sm89-win64-dlls.zip`) directly into `vsgmfss_fortuna/realtime/`.

### 3. Build GPU-Specific TensorRT Plans (One-Time, ~4–5 min)

```powershell
python scripts/build_plans.py
```

Generates the 3 TensorRT engines directly from the `.pkl` checkpoints into `vsgmfss_fortuna/models/realtime_v1/<GPU>_trt<VER>/`:
- `encoder1_phaseB_nhwc.plan`
- `mask_native_hwc8_1920x1088.plan`
- `fusion_phaseB_1920x1088.plan` (+ `fusion_native_heads_1920x1088.json`)

*(No TensorRT plans are needed for `MetricNet` or `FeatureNet`, which execute directly on the custom SM89 CUDA engines.)*

### 4. PotPlayer + VapourSynth Setup

Point PotPlayer's VapourSynth filter to [`examples/gmfss-base-kernel.vpy`](examples/gmfss-base-kernel.vpy):

```python
from vsgmfss_fortuna.realtime.player import desktop_clip

desktop_clip(VpsFilterSource, profile="native-kernel").set_output()
```

Healthy PotPlayer `Tab` OSD indicators for 23.976 → 47.952 fps playback:
- `Output FPS`: **`-> 47.95`**
- `Queue`: **`5–6`** steady
- `Jitter`: **`0–2 ms`**
- `Dropped`: **`0`**, `Sync Diff`: **`0`**

---

## Credits & License

- Built on [`HolyWu/vs-gmfss_fortuna`](https://github.com/HolyWu/vs-gmfss_fortuna) (MIT License) and [`98mxr/GMFSS_Fortuna`](https://github.com/98mxr/GMFSS_Fortuna).
- Released under the [MIT License](LICENSE).
