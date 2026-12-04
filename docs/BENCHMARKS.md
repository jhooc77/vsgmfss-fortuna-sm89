# Verified Benchmarks & Fidelity Audit (`v3.1.0`)

All measurements were gated by read-only `NVML` hardware telemetry on an undervolted **NVIDIA GeForce RTX 4070 Ti (`SM89`, 60 SMs, 48 MB L2)**:
- **Clocks**: `0.890 V @ 2505 MHz` core (`100%` locked), `+1000 MHz` memory (`11251 MHz` CUDA P2, `100%` locked)
- **Throttle Gate**: `SwPowerCap = 0` across **91/91 hardware-gated benchmark legs** (`100.0%` in-band `HW-PASS`)
- **Runtime**: Pure SM89 CUDA (`v3.1.0`, **0 TensorRT `.plan` files, 0 Triton kernels, 0 CuPy**), VapourSynth `profile="native-kernel"`, `mapped_output_verified = True`, `graph_fallback_count = 0`

---

## 1. Multi-Resolution Throughput vs Stock Upstream GMFSS Base FP16 (Locked `2505 / 11251 MHz`)

Real-time 1.0× input-pair budget for `24000/1001 fps` source = **`41.7083 ms/pair`**.

> **Honest Baseline Methodology**: Upstream `vsgmfss_fortuna.softsplat` fails on CuPy 13 (`compile_with_cache` removed). Rather than comparing against a slow PyTorch `scatter_add_` fallback (`~395 ms` at 1080p), Stock Upstream GMFSS Base FP16 is evaluated using our compiled CUDA `projection.dll` forward softsplat for true CUDA-to-CUDA parity, with matched packed-YUV10 I/O (`packed_yuv10_to_pinned_yuv10`) and matched endpoint-cache state (`1f cached` vs `1f cached`, `2f fresh` vs `2f fresh`).

### Native SM89 Dynamic Any-Resolution Speed Matrix (`23.976 fps` source)

| Resolution | Pure GPU `2×` (1f cached / 2f fresh) | End-to-End `2×` (`47.95 fps`) | End-to-End `3×` (`71.93 fps`) | End-to-End `4×` (`95.90 fps`) | Peak Steady VRAM |
|---|---:|---:|---:|---:|---:|
| **`640×480` (4:3 SD)** | **`4.78 / 5.34 ms`** | **`4.94 ms`** (`404.7 fps`, `8.44×` RT) | **`7.10 ms`** (`422.5 fps`, `5.87×` RT) | **`9.34 ms`** (`428.5 fps`, `4.47×` RT) | **`329 MB`** |
| **`854×480` (16:9 SD)** | **`6.22 / 6.92 ms`** | **`6.35–6.39 ms`** (`313–315 fps`, `6.55×` RT) | **`9.28–9.36 ms`** (`320–323 fps`, `4.47×` RT) | **`12.30–12.44 ms`** (`322–325 fps`, `3.37×` RT) | **`437 MB`** |
| **`1280×720` (720p HD)** | **`12.76 / 14.11 ms`** | **`12.84–12.91 ms`** (`155–156 fps`, `3.24×` RT) | **`18.80–18.95 ms`** (`158–160 fps`, `2.21×` RT) | **`24.85–25.08 ms`** (`160–161 fps`, `1.67×` RT) | **`813 MB`** |
| **`1920×800` (21:9 Scope)** | **`21.90 / 24.05 ms`** | **`21.99 ms`** (`90.9 fps`, `1.90×` RT) | — | — | **`1,227 MB`** |
| **`1440×1080` (4:3 HD)** | **`22.38 / 24.59 ms`** | **`22.48 ms`** (`89.0 fps`, `1.86×` RT) | — | — | **`1,227 MB`** |
| **`1920×1080` (1080p FHD)** | **`28.58–28.63 ms`** *(1f)* | **`28.45–28.68 ms`** (`69.7–70.3 fps`, `1.46×` RT) | **`40.62–41.64 ms`** (`72.0–73.9 fps`, `1.00–1.03×` RT) | **`53.89–54.53 ms`** (`73.4–74.2 fps`) | **`1,715 MB`** |
| **`2560×1440` (1440p QHD)** | **`58.97 / 64.13 ms`** | **`59.12 ms`** (`33.8 fps`, `0.71×` RT) | — | — | **`2,779 MB`** |
| **`3840×2160` (4K UHD)** | Zero-Dep Native CUDA PASS | — | — | — | **`4,532 MB`** |

### Matched Head-to-Head vs Stock Upstream GMFSS Base FP16 (`cuda_projection_dll`)

| Resolution | Stock FP16 Matched GPU (1f / 2f YUV10) | Native SM89 GPU (1f / 2f YUV10) | Matched GPU Speedup | Stock FP16 E2E `2×` | Native SM89 E2E `2×` | E2E Speedup | VRAM Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`854×480`** | `57.34 / 66.84 ms` | **`6.22 / 6.92 ms`** | **`9.22× / 9.65×`** | `69.31 ms` (`28.9 fps`) | **`6.39 ms`** (`312.9 fps`) | **`10.84×`** | **`-334 MB`** (`437` vs `771 MB`) |
| **`1280×720`** | `93.33 / 97.35 ms` | **`12.76 / 14.11 ms`** | **`7.31× / 6.90×`** | `111.80 ms` (`17.9 fps`) | **`12.91 ms`** (`154.9 fps`) | **`8.66×`** | **`-561 MB`** (`813` vs `1,374 MB`) |
| **`1920×1080`** | `298.68 / 305.00 ms` *(raw RGB)* | **`28.58–28.63 ms`** *(1f YUV)* | **`10.44–10.65×`** | `315.41 ms` (`6.3 fps`) | **`28.68 ms`** (`69.7 fps`) | **`11.00×`** | `1,705 MB` steady |
| **`2560×1440`** | `645.44 / 659.32 ms` | **`58.97 / 64.13 ms`** | **`10.95× / 10.28×`** | `682.22 ms` (`2.9 fps`) | **`59.12 ms`** (`33.8 fps`) | **`11.54×`** | **`-1,828 MB`** (`2,779` vs `4,607 MB`) |

- **PotPlayer Real-World Playback**: Sustained `47.95 fps` (`0` dropped frames, `0–2 ms` jitter) in PotPlayer (`Built-in D3D11 Video Renderer`, `CopyBack D3D11 DXVA`) simultaneously running **NVIDIA RTX Video HDR** and **NVIDIA RTX Video Super Resolution (`1080p → 1440p`)**.

---

## 2. Multi-Resolution Fidelity Audit (10-bit Weighted YUV420P PSNR & Flow EPE vs Strict Stock FP32)

Evaluated against strict Stock PyTorch FP32 GMFSS Base (`allow_tf32=False`), weighted `4:1:1` (`Y:U:V`) limited-range 10-bit BT.709:

### Multi-Resolution Fidelity Matrix

| Resolution | Slice | Native SM89 PSNR (Seq 1 / Seq 2) | Native Flow EPE | `IsoMaxY` / Band Seam / `G==E` / `3×` Seek |
|---|---|---:|---:|---|
| **`640×480`** | 16 pairs | **`75.34 / 73.06 dB`** | **`0.000283 px`** (`0 > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS |
| **`854×480`** | 16 pairs | **`74.92 / 72.47 dB`** | **`0.000456 px`** | `1` / `0` LSB / `0` LSB / PASS |
| **`1280×720`** | 16 pairs | **`75.40 / 70.65 dB`** | **`0.001703 px`** (`0 > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS |
| **`1920×800`** | 7 pairs | **`74.81 / 71.13 dB`** | **`0.003193 px`** (`0 > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS |
| **`1440×1080`** | 7 pairs | **`74.49 / 70.73 dB`** | **`0.004072 px`** | `1` / `0` LSB / `0` LSB / PASS |
| **`1920×1080`** | **92 pairs** | **`75.488 / 72.716 dB`** *(worst `74.78 / 69.04`)* | **`0.002934 px`** (`0/96.1M > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS (`49/49` endpoints exact) |
| **`1080×1920` Portrait** | 16 pairs | **`74.77 / 70.36 dB`** | **`0.007392 px`** (`0 > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS (`W_L3 % 16 == 8`) |
| **`2560×1440`** | 7 pairs | **`74.80 / 70.92 dB`** | **`0.005235 px`** (`0 > 0.5 px`) | `1` / `0` LSB / `0` LSB / PASS |
| **`3840×2160` 4K** | Isolated | **`77.034 dB`** *(GridNet+Tail vs FP32)* | — | `1` / `0` LSB / `capture → seam → 3× replay` `0` LSB |

### Exact Matched Frame-ID Quality Advantage vs Stock Upstream FP16

Every delta below is computed over the **exact same `(scene, frame_id)` intersection** (7 active-motion frames for `480p`/`720p`/`1440p`; all 92 held-out pairs for `1080p`):

| Resolution | Stock FP16 Matched PSNR (Seq 1 / Seq 2) | Native SM89 Matched PSNR (Seq 1 / Seq 2) | Matched PSNR Gain | Stock FP16 Flow EPE | Native SM89 Flow EPE | EPE Reduction |
|---|---:|---:|---:|---:|---:|---:|
| **`854×480`** *(7 matched)* | `67.15 / 56.72 dB` | **`73.60 / 71.70 dB`** | **`+6.44 / +14.98 dB`** | `0.008729 px` | **`0.000718 px`** | **`12.16×` lower** |
| **`1280×720`** *(7 matched)* | `67.28 / 57.13 dB` | **`74.77 / 70.38 dB`** | **`+7.49 / +13.25 dB`** | `0.023667 px` | **`0.002098 px`** | **`11.28×` lower** |
| **`1920×1080`** *(92 pairs)* | `64.27 / 59.41 dB` | **`75.49 / 72.72 dB`** | **`+11.22 / +13.30 dB`** | `0.063641 px` (`107,200 > 0.5`) | **`0.002934 px`** (`0 > 0.5`) | **`21.7×` lower** |
| **`2560×1440`** *(7 matched)* | `64.50 / 57.36 dB` | **`74.80 / 70.92 dB`** | **`+10.30 / +13.56 dB`** | `0.083819 px` | **`0.005235 px`** | **`16.01×` lower** |

### 1080p Multi-Factor Arbitrary-`t` Fidelity (All 92 Pairs × 4 Fractional Timesteps = 368 Frames)

| Dataset (46 pairs each) | `t = 1/3` | `t = 2/3` | `t = 1/4` | `t = 3/4` | Graph==Eager / Cross-`t` Leak / `3×` Seek |
|---|---:|---:|---:|---:|---|
| **Sequence 1** | **`75.43 dB`** | **`75.42 dB`** | **`75.37 dB`** | **`75.34 dB`** | **`0` LSB / `0` LSB / `0` LSB bit-exact** |
| **Sequence 2** | **`72.46 dB`** | **`72.55 dB`** | **`72.07 dB`** | **`72.12 dB`** | **`0` LSB / `0` LSB / `0` LSB bit-exact** |

---

## 3. Static SASS Audit (`232` Active SM89 GPU Kernels across 11 DLLs)

| Native DLL | Active Kernels | Max Regs | Stack / Local Spill | `LDL/STL` / `HMMA16` / `QMMA` | Hot-Loop `CALL` |
|---|---:|---:|---:|---:|---:|
| `encoder_l2_engine.dll` | 35 | 164 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `feature_l2_engine.dll` | 8 | 177 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `metric_l2_engine.dll` | 8 | 168 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `cuda_fa2.dll` | 22 | 255 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `motion_sm89.dll` | 27 | 255 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `gridnet_l2_engine.dll` | 21 | 255 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `tail_yuv_fused.dll` | 16 | 138 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `native_projection.dll` | 29 | 48 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `native_projection_interleaved.dll` | 42 | 96 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `projection.dll` | 24 | 48 | `0 B / 0 B` | `0 / 0 / 0` | `0` |
| `plane_copy.dll` *(AVX2 CPU)* | — | — | — | — | — |
| **Total Active Native Engine** | **232** | — | **`0 B / 0 B`** | **`0 / 0 / 0`** | **`0`** |

---

## 4. Dependency-Independence, Boundary & Memory-Safety Verification

- **Zero-Dependency Multi-Res Matrix**: Verified in fresh subprocesses with `tensorrt`, `triton`, and `cupy` blocked via `sys.meta_path` across **`130×128` P8/P10**, `640×480`, `854×480`, `1280×720`, `1440×1080`, `1920×800`, `1920×1080`, `1080×1920` portrait, `2560×1440`, `3840×2160` 4K, plus `vs.RGBS` and BT.601 fallback clips (`0` blocked imports, `mapped_output_verified = True`, `graph_fallback_count = 0`).
- **Hardened Edge & ABI Regressions**:
  - `compute-sanitizer --tool memcheck`: **`0 errors`** across `130×128` P8/P10 chroma tiles, `854×480` gather modes, misaligned `+1`-element projection views, and paired FA2 in-place cross kernels.
  - **4K Graph-Lifetime Safety**: `capture → verify_band_seam_bitwise → 64 MiB poison → 3× replay` verified `0`-LSB bit-exact with unchanged captured workspace pointers and workspace lock enforcement.
  - **GridNet v2 ABI Handshake**: 49 PE exports preserve all 24 legacy 120-byte exports alongside versioned 136-byte `GridNetWorkspaceV2` + `*_v2` exports validated before launch (`gridnet_abi_ready()`).
  - **Non-SM89 Fallback Parity**: Simulated SM86 execution verified pure-PyTorch CUDA softsplat (`_project_pair_torch_cuda`) dispatch bypassing `projection.dll` cleanly with `0` TensorRT/Triton/CuPy imports.
- **Checkpoint Security**: Automated AST scan verifies `weights_only=True` across all state-dict `torch.load` calls (`29/29`, `0` violations), plus per-key shape schema validation and post-cast FP16 finiteness guards.
