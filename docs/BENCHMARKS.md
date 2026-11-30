# Verified Benchmarks & Fidelity Audit

All measurements were gated by read-only `NVML` hardware telemetry:
- **GPU**: NVIDIA GeForce RTX 4070 Ti (`SM89`, 60 SMs, 48 MB L2)
- **Clocks**: Undervolted `0.890 V @ 2505 MHz` core (`100%` locked), `+1000 MHz` memory (`11251 MHz` CUDA P2, `100%` locked)
- **Power / Thermals**: `205–216 W`, `66–70 °C`, `SwPowerCap = 0` (`16/16` hardware-gate pass)
- **Runtime**: TensorRT `10.14.1.48.post1`, VapourSynth, `profile="native-kernel"`, `mapped_output_verified = True`, `0` CUDA-graph fallback warnings

---

## 1. End-to-End 1080p Throughput (`23.976 → 47.952 fps`, CUDA Decode)

1.0× real-time budget = `41.7083 ms/pair` | 1.1× target = `37.9167 ms/pair`.

| 1080p Benchmark | Prior Native TRT+Triton | **SM89 Hybrid Engine** | Delta | Real-Time Factor |
|---|---:|---:|---:|---:|
| **Clip A — Low-Cut Continuous** *(0-cut quiet live)* | `39.521 ms` (`1.055×`) | **`33.305 ms`** *(p50 `33.37`, p95 `34.50`, p99 `34.95`)* | **`-6.216 ms/pair`** | **`1.2523×`** |
| **Clip B — Mixed-Cut Continuous** *(480-pair A/B/B/A)* | `38.177 ms` (`1.093×`) | **`32.122 ms`** *(norm `33.270`)* | **`-6.055 ms/pair`** | **`1.2984×`** |
| **Pure GPU Graph — Clip A** (`cudaEvent`, 0-cut) | `37.768 ms` *(prep `4.27` + fin `33.50`)* | **`32.947 ms`** *(prep `3.01` + fin `29.94`)* | **`-4.820 ms/pair`** | **`1.2659×`** |
| **Pure GPU Graph — Clip B** (`cudaEvent`, 0-cut) | `37.641 ms` *(prep `4.26` + fin `33.38`)* | **`32.836 ms`** *(prep `2.99` + fin `29.85`)* | **`-4.805 ms/pair`** | **`1.2702×`** |

- Even at **`p99` (`34.95 ms`)** on a zero-cut 1080p stream, per-pair latency remains **`6.75 ms` under** the `41.71 ms` 1.0× budget.
- **PotPlayer Real-World Verification**: Sustained `47.95 fps` (`0` dropped frames) in PotPlayer (`Built-in D3D11 Video Renderer`, `CopyBack D3D11 DXVA`) running **NVIDIA RTX Video HDR** (`RGB10A2 -> R12G12B12`) and **NVIDIA RTX Video Super Resolution (`1080p → 1440p`)** simultaneously on the undervolted `2505 MHz` RTX 4070 Ti.

---

## 2. Held-Out Quality Gate (92 Interpolated Pairs vs Stock FP32 GMFSS Base)

10-bit limited-range YUV 4:2:0 weighted PSNR (`4:1:1` Y:U:V) against Stock PyTorch FP32 GMFSS Base (`allow_tf32=False`):

| Held-Out 1080p Dataset | Prior Native TRT+Triton | **SM89 Hybrid Engine** | Mean Gain | Worst-Frame Gain | Max 10-bit YUV Err | Bit-Exact Endpoints |
|---|---:|---:|---:|---:|---:|---:|
| **Sequence 1** (46 pairs) | `69.17268 dB` | **`71.44999 dB`** | **`+2.277 dB`** | **`+1.846 dB`** (`#2 70.951 dB`) | **`[14, 2, 3]`** *(was `[16, 2, 3]`)* | `49/49` |
| **Sequence 2** (46 pairs) | `66.68287 dB` | **`68.37077 dB`** | **`+1.688 dB`** | **`+0.703 dB`** (`#5 66.263 dB`) | **`[79, 5, 5]`** *(was `[93, 5, 6]`)* | `49/49` |

**92 out of 92 held-out interpolated frames** strictly improved over the prior pipeline. On the hardest active-motion frames of Sequence 2:
- Frame `#7`: Y-plane `MAE 0.289 → 0.226`, `max 93 → 64`, pixels `>=40` reduced `67 → 15`.
- Frame `#11`: `max 50 → 21`, pixels `>=40` reduced `6 → 0`.
- Frame `#19`: `max 75 → 15`, pixels `>=20` reduced `47 → 0`.
- Frame `#21`: `max 67 → 34`, pixels `>=40` reduced `13 → 0`.

---

## 3. Optical Flow EPE vs Stock FP32 `GMFlow` (`allow_tf32=False`)

Evaluated over **`7,311,360` bidirectional flow vectors** across 7 active-motion frames from both held-out sequences:
- **`0 / 7,311,360` vectors > `0.5 px`**.
- **7/7 frames strictly improved** across mean, p99, p99.9, and max EPE:

| Frame | Prior Pipeline Mean / Max EPE (px) | **SM89 Hybrid Mean / Max EPE (px)** |
|---|---:|---:|
| `Seq 1 #7` | `0.00585 / 0.103` | **`0.00424 / 0.046`** |
| `Seq 1 #10` | `0.00559 / 0.086` | **`0.00382 / 0.057`** |
| `Seq 1 #22` | `0.00489 / 0.271` | **`0.00406 / 0.212`** |
| `Seq 2 #7` | `0.00611 / 0.357` | **`0.00464 / 0.161`** |
| `Seq 2 #11` | `0.00588 / 0.317` | **`0.00444 / 0.128`** |
| `Seq 2 #19` | `0.00691 / 0.244` | **`0.00485 / 0.200`** |
| `Seq 2 #21` | `0.00653 / 0.371` | **`0.00538 / 0.170`** |

---

## 4. Isolated Per-Module A/B/B/A Breakdown (`2505 / 11251 MHz`)

| Stage | Prior Engine (ms) | SM89 Hybrid (ms) | Delta (ms) | Speedup | SASS Spills (`LDL / STL`) |
|---|---:|---:|---:|---:|---:|
| **`MetricNet` (4-band L2 CUDA)** | `2.4005` | **`1.2249`** | **`-1.1756`** | `1.96×` | `0 B` (`0 / 0`) |
| **GridNet `up04/05/14/15` (`IPluginV3`)** | `15.5787` *(full GridNet)* | **`14.4349`** | **`-1.1438`** | `1.08×` *(full)* | `0 B` (`0 / 0`) |
| **Motion FA2 (`cuda_fa2.dll`)** | `14.3351` *(full motion)* | **`13.2091`** | **`-1.1260`** | `1.09×` *(full)* | `0 B` (`0 / 0`) |
| **`FeatureNet` (4-band L2 CUDA)** | `2.2001` | **`1.3523`** | **`-0.8478`** | `1.63×` | `0 B` (`0 / 0`) |
| **GMFlow `encoder1` (`IPluginV3`)** | `2.0490` | **`1.3436`** | **`-0.7053`** | `1.53×` | `0 B` (`0 / 0`) |
| **GridNet Tail + Bilinear + YUV420P10** | `~0.86` | **`0.3778`** *(0.350 8-bit)* | **`-0.48`** | `2.28×` | `0 B` (`0 / 0`) |
| **Unified `fusion` + Tail + YUV420P10** | `15.5898` | **`14.2058`** | **`-1.3840`** | `1.10×` | `0 B` (`0 / 0`) |
