"""CUDA inference projection for GMFSS feature pairs. See project_pair."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_suffix(".dll")))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.workspace_bytes.argtypes = [integer]
    lib.workspace_bytes.restype = ctypes.c_size_t
    lib.project.argtypes = [ptr] * 8 + [integer] * 5 + [ptr]
    lib.project.restype = integer
    return lib


def _checked(status):
    if status:
        raise RuntimeError(f"GMFSS projection CUDA launch error {status}")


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

    lib = _library()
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
