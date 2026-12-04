"""Fixed-size GMFSS endpoint resizing and multi-timestep CUDA projection scale preparation.

Phase C Zero-Triton implementation:
- `projection_levels(flow, metric0, metric1, t=0.5, *, d_t=None)` dispatches to Track 1's
  native CUDA `projection_scales_t` kernel (when exported) with a pure-PyTorch CUDA
  fallback (zero Triton, 100% CUDA-graph safe, supports scalar `t` and device `d_t`).
- `resize_endpoints`, `resize_endpoints_phase16`, and `pack_metric` use pure-PyTorch CUDA
  ops (zero Triton import at module load or runtime).
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

_H_FULL, _W_FULL = 1088, 1920
_H_HALF, _W_HALF = 544, 960
_DIMS = ((544, 960), (272, 480), (136, 240))


@lru_cache(maxsize=1)
def _scales_cuda_fn():
    """Locate Track 1's CUDA `projection_scales_t` export if built, else return None."""
    root = Path(__file__).resolve().parent
    ptr = ctypes.c_void_p
    c_int = ctypes.c_int
    c_float = ctypes.c_float

    # Prefer Python wrapper in phaseC_gridnet if Track 1 exposes one directly.
    try:
        from . import phaseC_gridnet  # type: ignore[attr-defined]

        fn = getattr(phaseC_gridnet, "projection_levels_cuda", None) or getattr(
            phaseC_gridnet, "projection_scales_t", None
        )
        if callable(fn):
            return ("python", fn)
    except ImportError:
        pass

    # Otherwise probe Track 1's projection / gridnet DLLs for C export `projection_scales_t`.
    for dll_name in (
        "native_projection_interleaved.dll",
        "native_projection.dll",
        "gridnet_l2_engine.dll",
    ):
        dll_path = root / dll_name
        if not dll_path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(dll_path))
        except OSError:
            continue
        if hasattr(lib, "projection_scales_t_dt_hw"):
            fn = lib.projection_scales_t_dt_hw
            fn.argtypes = [
                ptr, ptr, ptr,      # flow, metric0, metric1
                ptr, ptr, ptr,      # flow_l1, flow_l2, flow_l3
                ptr, ptr, ptr,      # metric_l1, metric_l2, metric_l3
                c_float, ptr,       # t_scalar, d_t_ptr (nullable)
                c_int, c_int,       # h1, w1
                c_int, c_int,       # fp32_flow, fp32_metric
                ptr,                # stream
            ]
            fn.restype = c_int
            return ("c_dt_hw", fn)
        if hasattr(lib, "projection_scales_t_dt"):
            fn = lib.projection_scales_t_dt
            fn.argtypes = [
                ptr, ptr, ptr,      # flow, metric0, metric1
                ptr, ptr, ptr,      # flow_l1, flow_l2, flow_l3
                ptr, ptr, ptr,      # metric_l1, metric_l2, metric_l3
                c_float, ptr,       # t_scalar, d_t_ptr (nullable)
                c_int, c_int,       # fp32_flow, fp32_metric
                ptr,                # stream
            ]
            fn.restype = c_int
            return ("c_dt", fn)
        if hasattr(lib, "projection_scales_t"):
            fn = lib.projection_scales_t
            fn.argtypes = [
                ptr, ptr, ptr,      # flow, metric0, metric1
                ptr, ptr, ptr,      # flow_l1, flow_l2, flow_l3
                ptr, ptr, ptr,      # metric_l1, metric_l2, metric_l3
                c_float, c_float,   # t, one_minus_t
                c_int, c_int,       # fp32_flow, fp32_metric
                ptr,                # stream
            ]
            fn.restype = c_int
            return ("c_scalar", fn)
    return None


def reset_scales_cache() -> None:
    """Clear cached Track 1 CUDA projection_scales lookup (useful after DLL rebuild)."""
    _scales_cuda_fn.cache_clear()


def _ceil64(n: int) -> int:
    return ((int(n) + 63) // 64) * 64


def _pack_phase16(full: torch.Tensor) -> torch.Tensor:
    """Pack [1, 3, H_pad, W_pad] FP16 into [1, 16, H_pad//2, W_pad//2] channels_last (HWC8) phase16."""
    h_full, w_full = int(full.shape[-2]), int(full.shape[-1])
    h_half, w_half = h_full // 2, w_full // 2
    x = full.view(1, 3, h_half, 2, w_half, 2).permute(0, 2, 4, 3, 5, 1)
    out = torch.zeros((1, h_half, w_half, 4, 4), device=full.device, dtype=torch.float16)
    out[..., :3] = x.reshape(1, h_half, w_half, 4, 3)
    return out.reshape(1, h_half, w_half, 16).permute(0, 3, 1, 2)


def resize_endpoints(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize [1, 3, H_out, W_out] RGB to (H_pad x W_pad FP16, H_pad//2 x W_pad//2 FP16)."""
    if source.ndim != 4 or source.shape[0] != 1 or source.shape[1] != 3:
        raise ValueError(f"Expected [1, 3, H, W] RGB tensor, got {tuple(source.shape)}")
    h_in, w_in = int(source.shape[2]), int(source.shape[3])
    if h_in < 128 or w_in < 128 or (h_in & 1) != 0 or (w_in & 1) != 0:
        raise ValueError(f"Expected even dimensions >= 128x128, got ({h_in}, {w_in})")
    h_pad, w_pad = _ceil64(h_in), _ceil64(w_in)
    h_half, w_half = h_pad // 2, w_pad // 2
    clamped = source.float().clamp(0.0, 1.0)
    if h_pad == h_in and w_pad == w_in:
        full_f32 = clamped
    else:
        full_f32 = F.interpolate(clamped, size=(h_pad, w_pad), mode="bilinear", align_corners=False)
    half_f32 = F.interpolate(full_f32, size=(h_half, w_half), mode="bilinear", align_corners=False)
    return full_f32.half(), half_f32.half()


def resize_endpoints_phase16(
    source: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resize [1, 3, H_out, W_out] RGB to (phase16 HWC8, L1 RGB FP16, ImageNet-norm NHWC)."""
    full, half = resize_endpoints(source)
    phase16 = _pack_phase16(full)
    mean = torch.tensor((0.485, 0.456, 0.406), device=source.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=source.device, dtype=torch.float32).view(1, 3, 1, 1)
    norm = ((half.float() - mean) / std).half().permute(0, 2, 3, 1).contiguous()
    return phase16, half, norm


def pack_metric(
    image_grid: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    fwd: torch.Tensor,
    bwd: torch.Tensor,
) -> torch.Tensor:
    """Legacy fallback packer for NativeMetric (pure PyTorch CUDA, zero Triton)."""
    h, w = int(a.shape[-2]), int(a.shape[-1])
    rgb = torch.cat((a.float(), b.float()), dim=0)
    flow = torch.cat((fwd.float(), bwd.float()), dim=0)
    normalized = torch.cat(
        (flow[:, 0:1] * (2.0 / (w - 1)), flow[:, 1:2] * (2.0 / (h - 1))), dim=1
    )
    rgb_grid = (image_grid + normalized).permute(0, 2, 3, 1)
    warped_rgb = F.grid_sample(
        rgb.flip((0,)), rgb_grid, align_corners=True, padding_mode="zeros"
    )
    error = -(rgb - warped_rgb).abs().mean(dim=1, keepdim=True)
    y = torch.arange(h, device=a.device, dtype=torch.float32)
    x = torch.arange(w, device=a.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    px = gx.unsqueeze(0) + flow[:, 0]
    py = gy.unsqueeze(0) + flow[:, 1]
    flow_grid = torch.stack(
        (2.0 * px / (w - 1) - 1.0, 2.0 * py / (h - 1) - 1.0), dim=-1
    )
    warped_flow = F.grid_sample(
        flow.flip((0,)), flow_grid, align_corners=True, padding_mode="zeros"
    )
    length = torch.linalg.vector_norm(flow, dim=1)
    threshold = 0.01 * (length[0] + length[1]) + 0.5
    occluded = (torch.linalg.vector_norm(flow + warped_flow, dim=1) > threshold).float()
    return torch.cat(
        (
            rgb.reshape(1, 6, h, w),
            error.reshape(1, 2, h, w),
            normalized.reshape(1, 4, h, w),
            occluded.reshape(1, 2, h, w),
        ),
        dim=1,
    ).half()


def _ensure_vec4_aligned(t: torch.Tensor) -> torch.Tensor:
    align = 4 * t.element_size()
    return t if (t.data_ptr() % align) == 0 else t.clone()


def projection_levels(
    flow: torch.Tensor,
    metric0: torch.Tensor,
    metric1: torch.Tensor,
    t: float = 0.5,
    *,
    d_t: Optional[torch.Tensor] = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build scaled (flow0, flow1, metric0, metric1) inputs for L1/L2/L3 projection at timestep `t`.

    Exact Stock GMFSS scaling:
      - L1 (544x960): flow0*t, flow1*(1-t), metric0*t, metric1*(1-t)
      - L2 (272x480): interp(flow0*t)*0.5, interp(flow1*(1-t))*0.5, interp(metric0*t), interp(metric1*(1-t))
      - L3 (136x240): interp(flow0*t)*0.25, interp(flow1*(1-t))*0.25, interp(metric0*t), interp(metric1*(1-t))

    Uses Track 1's CUDA `projection_scales_t` when available (zero Triton), falling back
    to exact CUDA PyTorch ops (also zero Triton and CUDA-graph safe with `d_t`).
    """
    t_val = float(t)
    if d_t is None and (not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0):
        raise ValueError(f"Expected finite timestep t in [0, 1], got {t!r}")
    if d_t is not None:
        if (
            not isinstance(d_t, torch.Tensor)
            or not d_t.is_cuda
            or d_t.device != flow.device
            or d_t.dtype != torch.float32
            or d_t.numel() != 1
        ):
            raise ValueError("d_t must be a 1-element FP32 CUDA tensor on flow's device")
        if not torch.cuda.is_current_stream_capturing():
            dt_scalar = float(d_t.detach().item())
            if not math.isfinite(dt_scalar) or dt_scalar < 0.0 or dt_scalar > 1.0:
                raise ValueError(
                    f"Expected finite device timestep d_t in [0, 1], got {dt_scalar!r}"
                )
    if metric0.dtype != metric1.dtype or metric0.dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"metric0 and metric1 must share FP16 or FP32 dtype, got {metric0.dtype} vs {metric1.dtype}"
        )

    if flow.ndim != 4 or flow.shape[:2] != (2, 2):
        raise ValueError(f"Expected flow shape (2, 2, H1, W1), got {tuple(flow.shape)}")
    h1, w1 = int(flow.shape[2]), int(flow.shape[3])
    if h1 <= 0 or w1 <= 0 or (h1 & 3) != 0 or (w1 & 3) != 0:
        raise ValueError(f"Expected H1, W1 positive multiples of 4, got ({h1}, {w1})")
    dims = ((h1, w1), (h1 // 2, w1 // 2), (h1 // 4, w1 // 4))

    if (
        flow.is_cuda
        and metric0.shape == (1, 1, h1, w1)
        and metric1.shape == (1, 1, h1, w1)
        and flow.dtype in (torch.float16, torch.float32)
        and metric0.dtype in (torch.float16, torch.float32)
        and metric0.dtype == metric1.dtype
        and all(v.is_contiguous() and v.device == flow.device for v in (flow, metric0, metric1))
    ):
        backend = _scales_cuda_fn()
        if backend is not None:
            kind, fn = backend
            if kind == "python":
                return fn(flow, metric0, metric1, t=t_val, d_t=d_t)
            can_c = (
                kind == "c_dt_hw"
                or ((h1, w1) == (544, 960) and (kind == "c_dt" or (kind == "c_scalar" and d_t is None)))
            )
            if can_c:
                flow_in = _ensure_vec4_aligned(flow)
                m0_in = _ensure_vec4_aligned(metric0)
                m1_in = _ensure_vec4_aligned(metric1)
                dt_in = None if d_t is None else (d_t if (d_t.data_ptr() % 4) == 0 else d_t.clone())
                flows = [flow_in.new_empty((2, 2, h, w)) for h, w in dims]
                metrics = [m0_in.new_empty((2, 1, h, w)) for h, w in dims]
                with torch.cuda.device(flow_in.device):
                    stream = torch.cuda.current_stream(flow_in.device)
                    for tensor in (flow_in, m0_in, m1_in, *flows, *metrics):
                        tensor.record_stream(stream)
                    if dt_in is not None:
                        dt_in.record_stream(stream)
                    fp32_flow = int(flow_in.dtype == torch.float32)
                    fp32_metric = int(m0_in.dtype == torch.float32)
                    if kind == "c_dt_hw":
                        rc = fn(
                            flow_in.data_ptr(),
                            m0_in.data_ptr(),
                            m1_in.data_ptr(),
                            flows[0].data_ptr(),
                            flows[1].data_ptr(),
                            flows[2].data_ptr(),
                            metrics[0].data_ptr(),
                            metrics[1].data_ptr(),
                            metrics[2].data_ptr(),
                            t_val,
                            dt_in.data_ptr() if dt_in is not None else 0,
                            h1,
                            w1,
                            fp32_flow,
                            fp32_metric,
                            stream.cuda_stream,
                        )
                    elif kind == "c_dt":
                        rc = fn(
                            flow_in.data_ptr(),
                            m0_in.data_ptr(),
                            m1_in.data_ptr(),
                            flows[0].data_ptr(),
                            flows[1].data_ptr(),
                            flows[2].data_ptr(),
                            metrics[0].data_ptr(),
                            metrics[1].data_ptr(),
                            metrics[2].data_ptr(),
                            t_val,
                            dt_in.data_ptr() if dt_in is not None else 0,
                            fp32_flow,
                            fp32_metric,
                            stream.cuda_stream,
                        )
                    else:
                        rc = fn(
                            flow_in.data_ptr(),
                            m0_in.data_ptr(),
                            m1_in.data_ptr(),
                            flows[0].data_ptr(),
                            flows[1].data_ptr(),
                            flows[2].data_ptr(),
                            metrics[0].data_ptr(),
                            metrics[1].data_ptr(),
                            metrics[2].data_ptr(),
                            t_val,
                            1.0 - t_val,
                            fp32_flow,
                            fp32_metric,
                            stream.cuda_stream,
                        )
                    if rc != 0:
                        raise RuntimeError(f"projection_scales_t CUDA error {rc}")
                return [(*f.chunk(2), *m.chunk(2)) for f, m in zip(flows, metrics)]

    # Pure PyTorch CUDA fallback (zero Triton, supports arbitrary t & CUDA-graph d_t)
    if d_t is not None:
        t_flat = d_t.reshape(1)
        scale_vec = torch.cat((t_flat, 1.0 - t_flat), dim=0).view(2, 1, 1, 1)
        sf = scale_vec.to(dtype=flow.dtype)
        sm = scale_vec.to(dtype=metric0.dtype)
        f1 = flow * sf
        m1 = torch.cat((metric0, metric1), dim=0) * sm
    else:
        f0, f1_b = flow.chunk(2)
        f1 = torch.cat((f0 * t_val, f1_b * (1.0 - t_val)), dim=0)
        m1 = torch.cat((metric0 * t_val, metric1 * (1.0 - t_val)), dim=0)

    f2 = F.interpolate(f1, size=dims[1], mode="bilinear", align_corners=False) * 0.5
    f3 = F.interpolate(f1, size=dims[2], mode="bilinear", align_corners=False) * 0.25
    m2 = F.interpolate(m1, size=dims[1], mode="bilinear", align_corners=False)
    m3 = F.interpolate(m1, size=dims[2], mode="bilinear", align_corners=False)
    return [
        (*f1.chunk(2), *m1.chunk(2)),
        (*f2.chunk(2), *m2.chunk(2)),
        (*f3.chunk(2), *m3.chunk(2)),
    ]
