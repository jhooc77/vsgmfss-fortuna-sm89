"""Standalone verification, TRT build, and A/B/B/A benchmark harness for Phase B S5.

Usage:
    python -m realtime.test_phaseB_tail_yuv --mode unit
    python -m realtime.test_phaseB_tail_yuv --mode build-and-bench
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F

from .color import to_yuv
from .native_color import pack_native_yuv
from .phaseB_tail_yuv import (
    DEFAULT_CHECKPOINT,
    DEFAULT_JOINEDTAIL_ONNX,
    FusedTailYUV,
    build_notail_trt_plan,
    pack_tail_yuv,
)


class _PlanRunner:
    """Minimal standalone TensorRT engine runner (no package-root relative imports)."""

    def __init__(self, plan_path: Path):
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize {plan_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Could not create context for {plan_path}")

        def desc(n: str):
            fmt = self.engine.get_tensor_format(n)
            return (
                n,
                tuple(self.engine.get_tensor_shape(n)),
                torch.channels_last
                if fmt == trt.TensorFormat.HWC8
                else torch.contiguous_format,
            )

        self.ins = sorted(
            [desc(n) for n in self.engine if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        )
        self.outs = sorted(
            [desc(n) for n in self.engine if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        )

    def __call__(self, *values: torch.Tensor) -> list[torch.Tensor]:
        st = torch.cuda.current_stream()
        outs = []
        for (n, shape, fmt), v in zip(self.ins, values, strict=True):
            assert tuple(v.shape) == shape and v.is_contiguous(memory_format=fmt), (
                f"{n}: got {tuple(v.shape)} stride={v.stride()}, expected {shape} fmt={fmt}"
            )
            self.context.set_tensor_address(n, v.data_ptr())
            v.record_stream(st)
        for n, shape, fmt in self.outs:
            v = torch.empty(shape, device=values[0].device, dtype=torch.float16, memory_format=fmt)
            outs.append(v)
            self.context.set_tensor_address(n, v.data_ptr())
        if not self.context.execute_async_v3(st.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return outs

LIVE_PKG = Path(__file__).resolve().parent.parent
STAGED_DIR = LIVE_PKG / "models" / "realtime_v1"
STAGED_PLAN = STAGED_DIR / "fusion_phaseB_s5_notail_1920x1088.plan"
STAGED_CACHE = STAGED_DIR / "fusion_phaseB_s5_opt3tile.cache"


def live_fusion_plan_path() -> Path:
    dev_name = torch.cuda.get_device_name().replace(" ", "_")
    return (
        LIVE_PKG
        / "models"
        / "realtime_v1"
        / f"{dev_name}_trt{trt.__version__}"
        / "fusion_native_kernel_1920x1088.plan"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NvmlReader:
    """Strictly read-only NVML telemetry getter (zero write/clock/power calls)."""

    def __init__(self, index: int = 0):
        self.lib = ctypes.WinDLL("nvml.dll")
        assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) == 0

    def sample(self) -> dict:
        gr = ctypes.c_uint()
        mem = ctypes.c_uint()
        pwr = ctypes.c_uint()
        temp = ctypes.c_uint()
        reasons = ctypes.c_ulonglong()
        self.lib.nvmlDeviceGetClockInfo(self.handle, 0, ctypes.byref(gr))
        self.lib.nvmlDeviceGetClockInfo(self.handle, 2, ctypes.byref(mem))
        self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(pwr))
        self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(temp))
        self.lib.nvmlDeviceGetCurrentClocksEventReasons(self.handle, ctypes.byref(reasons))
        # Bit 0x4 = nvmlClocksEventReasonSwPowerCap
        return {
            "gr_mhz": int(gr.value),
            "mem_mhz": int(mem.value),
            "power_w": round(pwr.value / 1000.0, 2),
            "temp_c": int(temp.value),
            "sw_power_cap": int((reasons.value & 0x4) != 0),
        }

    def close(self) -> None:
        self.lib.nvmlShutdown()


def split_yuv_planes(buf: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = buf.detach().cpu().numpy()
    h, w = 1080, 1920
    c = h * w // 4
    return (
        arr[: h * w].reshape(h, w),
        arr[h * w : h * w + c].reshape(h // 2, w // 2),
        arr[-c:].reshape(h // 2, w // 2),
    )


def yuv_metrics(cand: torch.Tensor, ref: torch.Tensor, bits: int) -> dict:
    peak = float((1 << bits) - 1)
    cy, cu, cv = split_yuv_planes(cand)
    ry, ru, rv = split_yuv_planes(ref)
    out = {}
    mses = []
    for name, a, b in (("Y", cy, ry), ("U", cu, ru), ("V", cv, rv)):
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
        mse = float(np.mean(diff.astype(np.float64) ** 2))
        mses.append(mse)
        out[name] = {
            "max_abs": int(diff.max()),
            "mae": round(float(diff.mean()), 6),
            "pct_exact": round(float(np.mean(diff == 0) * 100.0), 4),
            "pct_le1": round(float(np.mean(diff <= 1) * 100.0), 4),
        }
    mse_411 = (4.0 * mses[0] + mses[1] + mses[2]) / 6.0
    psnr_411 = float("inf") if mse_411 == 0.0 else 10.0 * np.log10((peak * peak) / mse_411)
    out["psnr_411_db"] = round(psnr_411, 4) if np.isfinite(psnr_411) else "inf"

    # Explicit seam / border / corner checks on Y plane
    dy = np.abs(cy.astype(np.int32) - ry.astype(np.int32))
    out["Y_borders"] = {
        "corners_max": int(max(dy[0, 0], dy[0, -1], dy[-1, 0], dy[-1, -1])),
        "top_bot_max": int(max(dy[0, :].max(), dy[1, :].max(), dy[-2, :].max(), dy[-1, :].max())),
        "left_right_max": int(max(dy[:, 0].max(), dy[:, 1].max(), dy[:, -2].max(), dy[:, -1].max())),
        "x_seams_max": int(max(dy[:, x - 1 : x + 2].max() for x in range(120, 1920, 120))),
        "y_seams_30_max": int(max(dy[y - 1 : y + 2, :].max() for y in range(30, 1080, 30))),
    }
    return out


def torch_fp32_tail_ref(
    tail_feat_hwc8: torch.Tensor, bits: int, kernel: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Stock PyTorch FP32 tail -> clamp -> bilinear -> to_yuv reference."""
    sd = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
    ew = sd["residual_model_tail.upsample.0.weight"].cuda().float()
    eb = sd["residual_model_tail.upsample.0.bias"].cuda().float()
    lw = sd["residual_model_tail.conv_last.weight"].cuda().float()
    lb = sd["residual_model_tail.conv_last.bias"].cuda().float()

    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            x = tail_feat_hwc8.float()
            u = F.conv2d(x, ew, eb, padding=1)
            u = F.pixel_shuffle(u, 2)
            rgb1088 = F.conv2d(u, lw, lb, padding=1)
            rgb1080 = F.interpolate(
                rgb1088.clamp(0.0, 1.0), size=(1080, 1920), mode="bilinear", align_corners=False
            )
            yuv_fp32 = to_yuv(rgb1080, bits, kernel)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
    return rgb1088, yuv_fp32


def bench_cuda_graph_ms(fn, warmup: int = 30, iters: int = 120) -> float:
    stream = torch.cuda.Stream(priority=-1)
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    stream.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        ev0.record(stream)
        for _ in range(iters):
            g.replay()
        ev1.record(stream)
    stream.synchronize()
    return ev0.elapsed_time(ev1) / iters


def run_unit_tests() -> dict:
    nvml = NvmlReader()
    results = {"telemetry_start": nvml.sample(), "accuracy": {}, "cuda_graph": {}, "timing": {}}
    print("NVML start:", results["telemetry_start"], flush=True)

    torch.manual_seed(1234)
    # Mix smooth gradients, high-frequency edges, and slight out-of-range values to test clamping.
    base = torch.randn((1, 64, 544, 960), device="cuda", dtype=torch.float16) * 0.45
    yy = torch.linspace(-1.0, 1.0, 544, device="cuda", dtype=torch.float16).view(1, 1, 544, 1)
    xx = torch.linspace(-1.0, 1.0, 960, device="cuda", dtype=torch.float16).view(1, 1, 1, 960)
    base[:, 0:1] += yy
    base[:, 1:2] += xx
    tail_feat = base.contiguous(memory_format=torch.channels_last)

    for bits in (10, 8):
        dtype = torch.uint16 if bits == 10 else torch.uint8
        length = 1080 * 1920 * 3 // 2
        for kernel in ("lanczos", "bicubic"):
            key = f"{bits}bit_{kernel}"
            rgb1088_fp32, ref_fp32 = torch_fp32_tail_ref(tail_feat, bits, kernel)
            ref_phaseA = pack_native_yuv(rgb1088_fp32.half().contiguous(), bits, kernel)

            # Test both GPU destination and pinned host destination!
            dest_gpu = torch.empty(length, device="cuda", dtype=dtype)
            dest_pinned = torch.empty(length, dtype=dtype, pin_memory=True)
            pack_tail_yuv(tail_feat, bits, kernel, dest=dest_gpu, b_row_mode=0)
            pack_tail_yuv(tail_feat, bits, kernel, dest=dest_pinned, b_row_mode=0)
            torch.cuda.synchronize()

            gpu_vs_pinned_max = int(
                (dest_gpu.cpu().to(torch.int32) - dest_pinned.to(torch.int32)).abs().max().item()
            )
            assert gpu_vs_pinned_max == 0, f"GPU vs mapped pinned host mismatch: {gpu_vs_pinned_max}"

            m_vs_fp32 = yuv_metrics(dest_pinned, ref_fp32, bits)
            m_phaseA_vs_fp32 = yuv_metrics(ref_phaseA, ref_fp32, bits)
            m_vs_phaseA = yuv_metrics(dest_pinned, ref_phaseA, bits)
            results["accuracy"][key] = {
                "gpu_vs_pinned_max": gpu_vs_pinned_max,
                "s5_vs_fp32": m_vs_fp32,
                "phaseA_vs_fp32": m_phaseA_vs_fp32,
                "s5_vs_phaseA": m_vs_phaseA,
            }
            print(
                f"[{key}] S5 vs FP32: PSNR={m_vs_fp32['psnr_411_db']} dB "
                f"(PhaseA vs FP32: {m_phaseA_vs_fp32['psnr_411_db']} dB) | "
                f"max Y/U/V={m_vs_fp32['Y']['max_abs']}/{m_vs_fp32['U']['max_abs']}/{m_vs_fp32['V']['max_abs']} | "
                f"borders={m_vs_fp32['Y_borders']}",
                flush=True,
            )
            min_psnr = 79.0 if bits == 10 else 73.0
            assert m_vs_fp32["psnr_411_db"] >= min_psnr, (
                f"[{key}] S5 vs FP32 PSNR too low: {m_vs_fp32['psnr_411_db']} < {min_psnr}"
            )
            assert m_vs_fp32["psnr_411_db"] >= m_phaseA_vs_fp32["psnr_411_db"], (
                f"[{key}] S5 PSNR {m_vs_fp32['psnr_411_db']} < PhaseA {m_phaseA_vs_fp32['psnr_411_db']}"
            )
            for plane in ("Y", "U", "V"):
                assert m_vs_fp32[plane]["max_abs"] <= 1, (
                    f"[{key}] S5 vs FP32 {plane} max_abs={m_vs_fp32[plane]['max_abs']} > 1 LSB"
                )

            # Verify b_row_mode=1,2,3 (B_ROW=12,24,36) are bit-identical to mode 0 (B_ROW=18)!
            if kernel == "lanczos":
                for mode in (1, 2, 3):
                    d_alt = torch.empty(length, dtype=dtype, pin_memory=True)
                    pack_tail_yuv(tail_feat, bits, kernel, dest=d_alt, b_row_mode=mode)
                    torch.cuda.synchronize()
                    diff_m = int((d_alt.to(torch.int32) - dest_pinned.to(torch.int32)).abs().max().item())
                    assert diff_m == 0, f"b_row_mode={mode} differs from mode 0 by {diff_m}"

    # Query SM89 occupancy after configure
    from .phaseB_tail_yuv import _ensure_configured, _library

    _ensure_configured(torch.device("cuda"))
    b1, b2 = ctypes.c_int(), ctypes.c_int()
    assert _library().tail_yuv_get_occupancy(ctypes.byref(b1), ctypes.byref(b2)) == 0
    results["occupancy"] = {"stage1_ctas_per_sm": b1.value, "stage2_ctas_per_sm": b2.value}
    print(f"SM89 Occupancy: Stage1={b1.value} CTAs/SM, Stage2={b2.value} CTAs/SM", flush=True)

    # Test CUDA Graph capture + replay into 2 pinned host slots (matching PinnedPair)
    for bits in (10, 8):
        dtype = torch.uint16 if bits == 10 else torch.uint8
        length = 1080 * 1920 * 3 // 2
        slots = [torch.empty(length, dtype=dtype, pin_memory=True) for _ in range(2)]
        ws = torch.empty((2, 1080, 1920), device="cuda", dtype=torch.float16)
        fn = FusedTailYUV(bits, "lanczos", b_row_mode=0)
        eager_ref = pack_tail_yuv(tail_feat, bits, "lanczos", dest=torch.empty(length, dtype=dtype, pin_memory=True))
        torch.cuda.synchronize()

        stream = torch.cuda.Stream(priority=-1)
        with torch.cuda.stream(stream):
            for s in slots:
                fn(tail_feat, dest=s)
        stream.synchronize()
        graphs = []
        for s in slots:
            s.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                pack_tail_yuv(tail_feat, bits, "lanczos", dest=s, workspace=ws, weights=fn.weights, b_row_mode=0)
            graphs.append(g)
        with torch.cuda.stream(stream):
            for g in graphs:
                g.replay()
        stream.synchronize()
        for idx, s in enumerate(slots):
            max_d = int((s.to(torch.int32) - eager_ref.to(torch.int32)).abs().max().item())
            assert max_d == 0, f"CUDA Graph replay slot {idx} mismatch: {max_d}"
        results["cuda_graph"][f"{bits}bit"] = "PASS (0 max diff across 2 pinned host slots)"
        print(f"[CUDA Graph {bits}-bit mapped pinned host] PASS", flush=True)

    # Isolated CUDA-graph timing: S5 tail_yuv_fused (B_ROW=30/45/60/90, pinned & GPU dest) vs pack_native_yuv
    rgb1088_fp16 = torch.rand((1, 3, 1088, 1920), device="cuda", dtype=torch.float16)
    ws = torch.empty((2, 1080, 1920), device="cuda", dtype=torch.float16)
    for bits in (10, 8):
        dtype = torch.uint16 if bits == 10 else torch.uint8
        dest_p = torch.empty(1080 * 1920 * 3 // 2, dtype=dtype, pin_memory=True)
        dest_g = torch.empty(1080 * 1920 * 3 // 2, device="cuda", dtype=dtype)
        fn = FusedTailYUV(bits, "lanczos", b_row_mode=0)

        t_pack = bench_cuda_graph_ms(lambda: pack_native_yuv(rgb1088_fp16, bits, "lanczos", dest=dest_p))
        t_modes = {}
        for mode, brow in ((0, 30), (1, 36), (2, 24), (3, 45)):
            t_modes[f"B_ROW={brow}"] = round(
                bench_cuda_graph_ms(
                    lambda m=mode: pack_tail_yuv(
                        tail_feat, bits, "lanczos", dest=dest_p, workspace=ws, weights=fn.weights, b_row_mode=m
                    )
                ),
                4,
            )
        t_s1 = round(
            bench_cuda_graph_ms(
                lambda: pack_tail_yuv(
                    tail_feat, bits, "lanczos", dest=dest_p, workspace=ws, weights=fn.weights, b_row_mode=100
                )
            ),
            4,
        )
        t_s2 = round(
            bench_cuda_graph_ms(
                lambda: pack_tail_yuv(
                    tail_feat, bits, "lanczos", dest=dest_p, workspace=ws, weights=fn.weights, b_row_mode=200
                )
            ),
            4,
        )
        t_gpu_dest = round(
            bench_cuda_graph_ms(
                lambda: pack_tail_yuv(
                    tail_feat, bits, "lanczos", dest=dest_g, workspace=ws, weights=fn.weights, b_row_mode=0
                )
            ),
            4,
        )
        telem = nvml.sample()
        results["timing"][f"{bits}bit_mapped"] = {
            "pack_native_yuv_ms": round(t_pack, 4),
            "tail_yuv_fused_ms": t_modes,
            "stage1_only_ms": t_s1,
            "stage2_only_ms": t_s2,
            "tail_yuv_fused_gpu_dest_ms": t_gpu_dest,
            "telemetry": telem,
        }
        print(
            f"[Isolated Timing {bits}-bit mapped] pack_native_yuv={t_pack:.4f} ms | "
            f"tail_yuv_fused={t_modes} | s1={t_s1:.4f} s2={t_s2:.4f} | gpu_dest={t_gpu_dest:.4f} ms | NVML={telem}",
            flush=True,
        )

    nvml.close()
    return results


class LayerProfiler(trt.IProfiler):
    def __init__(self):
        super().__init__()
        self.times = {}

    def report_layer_time(self, layer_name: str, ms: float) -> None:
        self.times.setdefault(layer_name, []).append(ms)


def profile_trt_engine(engine: _PlanRunner, inputs: tuple[torch.Tensor, ...], iters: int = 30) -> dict:
    # Use a fresh temporary context so IProfiler is never attached to the benchmark context.
    ctx = engine.engine.create_execution_context()
    prof = LayerProfiler()
    ctx.profiler = prof
    st = torch.cuda.current_stream()

    def run_once():
        outs = []
        for (n, shape, fmt), v in zip(engine.ins, inputs, strict=True):
            ctx.set_tensor_address(n, v.data_ptr())
        for n, shape, fmt in engine.outs:
            v = torch.empty(shape, device=inputs[0].device, dtype=torch.float16, memory_format=fmt)
            outs.append(v)
            ctx.set_tensor_address(n, v.data_ptr())
        assert ctx.execute_async_v3(st.cuda_stream)
        return outs

    for _ in range(10):
        run_once()
    torch.cuda.synchronize()
    prof.times.clear()
    for _ in range(iters):
        run_once()
    torch.cuda.synchronize()
    summary = {k: float(np.mean(v)) for k, v in prof.times.items()}
    return summary


def run_build_and_bench(skip_build: bool = False, b_row_mode: int = 0) -> dict:
    nvml = NvmlReader()
    results = {"telemetry_start": nvml.sample(), "b_row_mode": b_row_mode}
    print("NVML start:", results["telemetry_start"], flush=True)

    if not skip_build or not STAGED_PLAN.is_file():
        print(f"Building {STAGED_PLAN} (opt3tile recipe: opt=3, tiling=FAST, avg=4, ws=2500MiB)...", flush=True)
        t0 = time.perf_counter()
        plan_bytes = build_notail_trt_plan(
            DEFAULT_JOINEDTAIL_ONNX,
            STAGED_PLAN,
            save_timing_cache=STAGED_CACHE,
            workspace_mb=2500,
            avg_timing_iterations=4,
        )
        dt = time.perf_counter() - t0
        print(f"Built {STAGED_PLAN.name}: {len(plan_bytes)/1e6:.2f} MB in {dt:.1f}s", flush=True)
        results["build_seconds"] = round(dt, 1)
    else:
        print(f"Loaded existing {STAGED_PLAN}", flush=True)

    results["staged_plan_bytes"] = STAGED_PLAN.stat().st_size
    results["staged_plan_sha256"] = sha256_file(STAGED_PLAN)
    live_path = live_fusion_plan_path()
    results["live_plan_sha256"] = sha256_file(live_path)

    live_eng = _PlanRunner(live_path)
    s5_eng = _PlanRunner(STAGED_PLAN)

    # EngineInspector check: verify zero reformat on tail_feat output
    insp = s5_eng.engine.create_engine_inspector()
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    s5_layers = info.get("Layers", [])
    insp_live = live_eng.engine.create_engine_inspector()
    live_layers = json.loads(insp_live.get_engine_information(trt.LayerInformationFormat.JSON)).get("Layers", [])
    print(f"Live layers: {len(live_layers)} | S5 no-tail layers: {len(s5_layers)}", flush=True)
    print("S5 last 5 layers:", [(l.get("LayerType"), l.get("Name")) for l in s5_layers[-5:]], flush=True)
    results["live_num_layers"] = len(live_layers)
    results["s5_num_layers"] = len(s5_layers)
    results["s5_bindings_out"] = [
        (n, list(s5_eng.engine.get_tensor_shape(n)), s5_eng.engine.get_tensor_format(n).name)
        for n in s5_eng.engine
        if s5_eng.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
    ]

    # Shared GridNet inputs
    torch.manual_seed(777)
    in0 = torch.rand((1, 12, 544, 960), device="cuda", dtype=torch.float16)
    in1 = torch.randn((1, 128, 544, 960), device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last) * 0.25
    in2 = torch.randn((1, 256, 272, 480), device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last) * 0.25
    in3 = torch.randn((1, 384, 136, 240), device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last) * 0.25
    ins = (in0, in1, in2, in3)

    # 1) Full GridNet + Tail + YUV numerical accuracy vs Stock PyTorch FP32 GridNet & vs Live TRT
    sys.path.insert(0, str(LIVE_PKG.parent))
    from vsgmfss_fortuna.FusionNet_b import GridNet
    from vsgmfss_fortuna.realtime.build import native_activations

    gold = GridNet().eval()
    gold.load_state_dict(torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True))
    native_activations(gold)
    # Match live fusion_native_kernel: input1/2/3 already had head PReLU applied?
    # Wait: live fusion_native_kernel strips head1/2/3 LeakyRelu; apply head1/2/3 slopes in reverse
    # OR simply compare on positive-ish inputs / run gold with head1/2/3 identity!
    # Cleanest: make gold's head1/2/3.0 Identity so gold computes the EXACT same math as fusion_native_kernel!
    gold.residual_model_head1[0] = torch.nn.Identity()
    gold.residual_model_head2[0] = torch.nn.Identity()
    gold.residual_model_head3[0] = torch.nn.Identity()
    gold = gold.cuda()

    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        gold_rgb1088 = gold(in0.float(), in1.float(), in2.float(), in3.float())
        gold_rgb1080 = F.interpolate(
            gold_rgb1088.clamp(0.0, 1.0), size=(1080, 1920), mode="bilinear", align_corners=False
        )
    torch.backends.cudnn.allow_tf32 = prev_tf32

    (live_rgb1088,) = live_eng(*ins)
    (s5_tail_feat,) = s5_eng(*ins)
    torch.cuda.synchronize()

    results["full_accuracy"] = {}
    for bits in (10, 8):
        dtype = torch.uint16 if bits == 10 else torch.uint8
        length = 1080 * 1920 * 3 // 2
        gold_yuv = to_yuv(gold_rgb1080, bits, "lanczos")
        live_yuv = torch.empty(length, dtype=dtype, pin_memory=True)
        s5_yuv = torch.empty(length, dtype=dtype, pin_memory=True)
        pack_native_yuv(live_rgb1088, bits, "lanczos", dest=live_yuv)
        pack_tail_yuv(s5_tail_feat, bits, "lanczos", dest=s5_yuv, b_row_mode=b_row_mode)
        torch.cuda.synchronize()

        m_live_gold = yuv_metrics(live_yuv, gold_yuv, bits)
        m_s5_gold = yuv_metrics(s5_yuv, gold_yuv, bits)
        m_s5_live = yuv_metrics(s5_yuv, live_yuv, bits)
        results["full_accuracy"][f"{bits}bit"] = {
            "live_vs_fp32_gold": m_live_gold,
            "s5_vs_fp32_gold": m_s5_gold,
            "s5_vs_live": m_s5_live,
        }
        print(
            f"[Full GridNet+YUV {bits}-bit] Live vs FP32={m_live_gold['psnr_411_db']} dB | "
            f"S5 vs FP32={m_s5_gold['psnr_411_db']} dB | "
            f"S5 vs Live: PSNR={m_s5_live['psnr_411_db']} dB, "
            f"max Y/U/V={m_s5_live['Y']['max_abs']}/{m_s5_live['U']['max_abs']}/{m_s5_live['V']['max_abs']}",
            flush=True,
        )
        min_full_psnr = 65.0 if bits == 10 else 59.0
        assert m_s5_gold["psnr_411_db"] >= min_full_psnr, (
            f"[Full {bits}-bit] S5 vs FP32 PSNR too low: {m_s5_gold['psnr_411_db']} < {min_full_psnr}"
        )
        assert m_s5_gold["psnr_411_db"] >= m_live_gold["psnr_411_db"] - 0.1, (
            f"[Full {bits}-bit] S5 vs FP32 ({m_s5_gold['psnr_411_db']}) regressed below Live ({m_live_gold['psnr_411_db']})"
        )
        for plane in ("Y", "U", "V"):
            assert m_s5_live[plane]["max_abs"] <= 2, (
                f"[Full {bits}-bit] S5 vs Live {plane} max_abs={m_s5_live[plane]['max_abs']} > 2 LSB"
            )

    # 2) TRT EngineInspector tactic diff + IProfiler body vs tail breakdown (tactic drift check!)
    live_by_name = {l.get("Name"): l for l in live_layers}
    s5_by_name = {l.get("Name"): l for l in s5_layers}
    live_prof = profile_trt_engine(live_eng, ins, iters=30)
    s5_prof = profile_trt_engine(s5_eng, ins, iters=30)
    live_tail_items = {
        k: round(v, 4)
        for k, v in live_prof.items()
        if "tail_" in k or "image" in k or "ONNXTRT_ShapeShuffle" in k
    }
    live_tail_ms = sum(live_tail_items.values())
    live_body_ms = sum(live_prof.values()) - live_tail_ms
    s5_body_ms = sum(s5_prof.values())

    tactic_diffs = []
    for name, sl in s5_by_name.items():
        ll = live_by_name.get(name)
        st = sl.get("TacticName", sl.get("TacticValue"))
        lt = ll.get("TacticName", ll.get("TacticValue")) if ll else None
        if st != lt:
            tactic_diffs.append(
                {
                    "name": name,
                    "live_ms": round(live_prof.get(name, 0.0), 4),
                    "s5_ms": round(s5_prof.get(name, 0.0), 4),
                    "delta_ms": round(s5_prof.get(name, 0.0) - live_prof.get(name, 0.0), 4),
                    "live_tactic": str(lt)[:80],
                    "s5_tactic": str(st)[:80],
                }
            )
    tactic_diffs.sort(key=lambda x: abs(x["delta_ms"]), reverse=True)

    results["trt_iprofiler"] = {
        "live_total_ms": round(sum(live_prof.values()), 4),
        "live_body_ms": round(live_body_ms, 4),
        "live_tail_ms": round(live_tail_ms, 4),
        "live_tail_layer_count": len(live_tail_items),
        "s5_body_ms": round(s5_body_ms, 4),
        "body_tactic_drift_ms": round(s5_body_ms - live_body_ms, 4),
        "tactic_diff_count": len(tactic_diffs),
        "top_tactic_diffs": tactic_diffs[:10],
        "live_tail_layers": live_tail_items,
    }
    print(
        "TRT IProfiler:",
        {k: v for k, v in results["trt_iprofiler"].items() if k not in ("live_tail_layers", "top_tactic_diffs")},
        flush=True,
    )
    for d in tactic_diffs[:6]:
        print("  tactic_diff:", d, flush=True)

    # 3) Full Interleaved A/B/B/A/A/B/B/A CUDA Graph Benchmark (median + mean) at 2505/11251 MHz!
    ws = torch.empty((2, 1080, 1920), device="cuda", dtype=torch.float16)
    results["abba_e2e_fusion_yuv"] = {}
    for bits in (10, 8):
        dtype = torch.uint16 if bits == 10 else torch.uint8
        dest_p = torch.empty(1080 * 1920 * 3 // 2, dtype=dtype, pin_memory=True)
        fn = FusedTailYUV(bits, "lanczos", b_row_mode=b_row_mode)

        def run_live():
            (rgb,) = live_eng(*ins)
            pack_native_yuv(rgb, bits, "lanczos", dest=dest_p)

        def run_s5():
            (feat,) = s5_eng(*ins)
            pack_tail_yuv(feat, bits, "lanczos", dest=dest_p, workspace=ws, weights=fn.weights, b_row_mode=b_row_mode)

        # Warm GPU clocks to 2505/11251 MHz before recording A/B/B/A
        bench_cuda_graph_ms(run_live, warmup=10, iters=20)
        live_runs, s5_runs, samples = [], [], []
        for tag in ("A", "B", "B", "A", "A", "B", "B", "A"):
            ms = bench_cuda_graph_ms(run_live if tag == "A" else run_s5, warmup=15, iters=60)
            samples.append(nvml.sample())
            (live_runs if tag == "A" else s5_runs).append(round(ms, 4))

        live_med = float(np.median(live_runs))
        s5_med = float(np.median(s5_runs))
        live_mean = float(np.mean(live_runs))
        s5_mean = float(np.mean(s5_runs))
        delta_med = s5_med - live_med
        delta_mean = s5_mean - live_mean

        # Interleaved TRT-only A/B/B/A and isolated Tail+YUV timing on real s5_tail_feat!
        lt1 = bench_cuda_graph_ms(lambda: live_eng(*ins), warmup=15, iters=60)
        st1 = bench_cuda_graph_ms(lambda: s5_eng(*ins), warmup=15, iters=60)
        st2 = bench_cuda_graph_ms(lambda: s5_eng(*ins), warmup=15, iters=60)
        lt2 = bench_cuda_graph_ms(lambda: live_eng(*ins), warmup=15, iters=60)
        live_trt_only = 0.5 * (lt1 + lt2)
        s5_trt_only = 0.5 * (st1 + st2)

        s5_kernel_only = bench_cuda_graph_ms(
            lambda: pack_tail_yuv(s5_tail_feat, bits, "lanczos", dest=dest_p, workspace=ws, weights=fn.weights, b_row_mode=b_row_mode),
            warmup=30,
            iters=120,
        )
        pack_only = bench_cuda_graph_ms(
            lambda: pack_native_yuv(live_rgb1088, bits, "lanczos", dest=dest_p),
            warmup=30,
            iters=120,
        )

        entry = {
            "live_fusion_plus_yuv_med_ms": round(live_med, 4),
            "live_fusion_plus_yuv_mean_ms": round(live_mean, 4),
            "live_runs": live_runs,
            "s5_notail_plus_fused_med_ms": round(s5_med, 4),
            "s5_notail_plus_fused_mean_ms": round(s5_mean, 4),
            "s5_runs": s5_runs,
            "net_delta_med_ms": round(delta_med, 4),
            "net_delta_mean_ms": round(delta_mean, 4),
            "live_trt_only_ms": round(live_trt_only, 4),
            "live_trt_runs": [round(lt1, 4), round(lt2, 4)],
            "s5_trt_only_ms": round(s5_trt_only, 4),
            "s5_trt_runs": [round(st1, 4), round(st2, 4)],
            "trt_only_delta_ms": round(s5_trt_only - live_trt_only, 4),
            "isolated_pack_native_yuv_ms": round(pack_only, 4),
            "isolated_tail_yuv_fused_ms": round(s5_kernel_only, 4),
            "nvml_samples": samples,
        }
        results["abba_e2e_fusion_yuv"][f"{bits}bit"] = entry
        print(
            f"[ABBA Full GridNet+YUV {bits}-bit mapped] "
            f"Live med={live_med:.4f} (mean={live_mean:.4f}, {live_runs}) vs "
            f"S5 med={s5_med:.4f} (mean={s5_mean:.4f}, {s5_runs}) | "
            f"NET DELTA med={delta_med:+.4f} ms (mean={delta_mean:+.4f}) | "
            f"TRT-only: {live_trt_only:.4f}->{s5_trt_only:.4f} ({s5_trt_only-live_trt_only:+.4f}), "
            f"isolated: pack={pack_only:.4f} vs s5={s5_kernel_only:.4f} | "
            f"NVML={samples[-1]}",
            flush=True,
        )

    nvml.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "build-and-bench", "all"), default="unit")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--b-row-mode", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    out = {}
    if args.mode in ("unit", "all"):
        out["unit"] = run_unit_tests()
    if args.mode in ("build-and-bench", "all"):
        out["build_and_bench"] = run_build_and_bench(
            skip_build=args.skip_build, b_row_mode=args.b_row_mode
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf8")
        print(f"Wrote results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
