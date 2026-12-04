"""CUDA inference projection for GMFSS feature pairs. See project_pair.

Dispatches to compiled SM89 `projection.dll` on compute capability (8, 9) with
`4 * elem_size` vector alignment guards, and falls back to an exact pure-PyTorch
CUDA forward softsplat (`_project_pair_torch_cuda`) on non-SM89 GPUs (SM86/SM80/etc.)
or when `projection.dll` is unavailable.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _try_library() -> Optional[ctypes.CDLL]:
    """Load `projection.dll` without poisoning cache on failure."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    dll_path = Path(__file__).with_suffix(".dll")
    if not dll_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(dll_path))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        lib.workspace_bytes.argtypes = [integer]
        lib.workspace_bytes.restype = ctypes.c_size_t
        lib.project.argtypes = [ptr] * 8 + [integer] * 5 + [ptr]
        lib.project.restype = integer
    except (OSError, AttributeError):
        return None
    _LIB_CACHE = lib
    return lib


def _library() -> ctypes.CDLL:
    lib = _try_library()
    if lib is None:
        raise OSError(f"Could not load GMFSS projection DLL at {Path(__file__).with_suffix('.dll')}")
    return lib


def _checked(status: int) -> None:
    if status:
        raise RuntimeError(f"GMFSS projection CUDA launch error {status}")


def _ensure_vec4_aligned(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure base address is aligned to `4 * element_size()` before CUDA vector loads."""
    align = 4 * tensor.element_size()
    if (int(tensor.data_ptr()) % align) != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


@torch.no_grad()
def _project_pair_torch_cuda(
    a: torch.Tensor,
    b: torch.Tensor,
    flow0: torch.Tensor,
    flow1: torch.Tensor,
    metric0: torch.Tensor,
    metric1: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch CUDA forward softsplat matching `projection.cu` for non-SM89 GPUs.

    Computes `exp(clamp(metric, -20, 20))`, bilinear FP32 `scatter_add_` across the 4
    destination neighbors, normalizes by `den + 1e-7`, casts to FP16, and concatenates
    forward/backward results along channels (`[1, 2*C, H, W]`). Zero CPU-GPU sync.
    """
    _, c, h, w = a.shape
    n = h * w
    dev = a.device
    with torch.cuda.device(dev):
        py = torch.arange(h, device=dev, dtype=torch.float32)[:, None]
        px = torch.arange(w, device=dev, dtype=torch.float32)[None, :]
        zero_f = torch.zeros((), device=dev, dtype=torch.float32)
        zero_i = torch.zeros((), device=dev, dtype=torch.int64)

        outputs = []
        for src, flow, metric in ((a, flow0, metric0), (b, flow1, metric1)):
            x = px + flow[0, 0].float()
            y = py + flow[0, 1].float()
            in_bounds = (x > -1.0) & (y > -1.0) & (x < float(w)) & (y < float(h))
            ix = torch.floor(x).to(torch.int64)
            iy = torch.floor(y).to(torch.int64)
            dx = x - ix.to(torch.float32)
            dy = y - iy.to(torch.float32)

            imp = torch.where(
                in_bounds,
                torch.exp(metric[0, 0].float().clamp(-20.0, 20.0)),
                zero_f,
            )
            imp_flat = imp.reshape(n)
            w_src = torch.where(
                in_bounds.reshape(1, n),
                src[0].float().reshape(c, n) * imp_flat.unsqueeze(0),
                zero_f,
            )

            num = torch.zeros((c, n), device=dev, dtype=torch.float32)
            den = torch.zeros((1, n), device=dev, dtype=torch.float32)

            for row in (0, 1):
                wy = dy if row else (1.0 - dy)
                yy = iy + row
                valid_y = in_bounds & (yy >= 0) & (yy < h)
                for col in (0, 1):
                    wx = dx if col else (1.0 - dx)
                    xx = ix + col
                    valid = valid_y & (xx >= 0) & (xx < w)
                    frac = torch.where(valid, wx * wy, zero_f).reshape(n)
                    dest_idx = torch.where(valid, yy * w + xx, zero_i).reshape(n)
                    den[0].scatter_add_(0, dest_idx, imp_flat * frac)
                    for c0 in range(0, c, 32):
                        c1 = min(c0 + 32, c)
                        contrib = w_src[c0:c1] * frac.unsqueeze(0)
                        num[c0:c1].scatter_add_(
                            1, dest_idx.unsqueeze(0).expand(c1 - c0, n), contrib
                        )

            out_dir = (num / (den + 1.0e-7)).to(dtype=torch.float16).reshape(1, c, h, w)
            outputs.append(out_dir)
        return torch.cat(outputs, dim=1).contiguous()


@torch.no_grad()
def project_pair(a, b, flow0, flow1, metric0, metric1):
    """Project two [1,C,H,W] FP16 tensors and concatenate along channels.

    Flow is [1,2,H,W] in level pixels (x, y). Metric is [1,1,H,W] before exp.
    Apply timestep scaling before the call. All tensors must be contiguous CUDA
    tensors on one device. Flow and metric each support either FP16 or FP32.
    Runs asynchronously on the current PyTorch stream. Inference only.
    """
    if a.ndim != 4 or a.shape != b.shape or a.shape[0] != 1:
        raise ValueError("features must have matching [1,C,H,W] shapes")
    _, c, h, w = a.shape
    n = h * w
    if min(c, h, w) < 1 or max(8 * n, 2 * c * n) >= 2**31:
        raise ValueError("empty shape or shape exceeds 32-bit CUDA indexing")
    args = (a, b, flow0, flow1, metric0, metric1)
    if not a.is_cuda or any(
        t.device != a.device or not t.is_contiguous() for t in args
    ):
        raise ValueError(
            "all inputs must be contiguous CUDA tensors on the same device"
        )
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("features must be FP16")
    for first, second, channels in ((flow0, flow1, 2), (metric0, metric1, 1)):
        if first.shape != (1, channels, h, w) or second.shape != first.shape:
            raise ValueError(f"expected matching [1,{channels},{h},{w}] inputs")
        if (
            first.dtype not in (torch.float16, torch.float32)
            or first.dtype != second.dtype
        ):
            raise TypeError("direction pairs must have matching FP16 or FP32 dtype")

    lib = _try_library() if torch.cuda.get_device_capability(a.device) == (8, 9) else None
    if lib is None:
        return _project_pair_torch_cuda(a, b, flow0, flow1, metric0, metric1)

    args = tuple(_ensure_vec4_aligned(t) for t in args)
    with torch.cuda.device(a.device):
        stream = torch.cuda.current_stream(a.device)
        for tensor in args:
            tensor.record_stream(stream)
        work = torch.empty(lib.workspace_bytes(n), dtype=torch.uint8, device=a.device)
        out = a.new_empty((1, 2 * c, h, w))
        _checked(
            lib.project(
                *(t.data_ptr() for t in args),
                work.data_ptr(),
                out.data_ptr(),
                c,
                h,
                w,
                int(flow0.dtype == torch.float32),
                int(metric0.dtype == torch.float32),
                stream.cuda_stream,
            )
        )
    return out
