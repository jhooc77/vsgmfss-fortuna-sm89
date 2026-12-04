"""Native GMFSS Base synthesis with Phase C Zero-TRT Winograd L2-Banded GridNet.

Architecture:
- `run_shared(a, b) -> (motion, m0, m1)`: executes GMFlow Motion + MetricNet ONCE
  per source pair (completely `t`-independent).
- `synthesize_at(a, b, shared, t=0.5, *, dest=None, bits=None, kernel="lanczos", d_t=None)`:
  executes per-`t` projection scales + Banded Destination-Pull Projection + Zero-TRT
  Winograd L2-Banded `PhaseCGridNetEngine` + chained Tail writing directly into a
  validated mapped pinned-host or CUDA YUV420P8/P10 buffer (or returning pre-tail/RGB).
- Zero top-level TensorRT/Triton imports; legacy TRT engines are lazy-imported only if
  Phase C SM89 DLLs are unavailable.
"""

from __future__ import annotations

from collections import deque
import ctypes
from functools import lru_cache
import json
import math
from pathlib import Path
from threading import Lock
from typing import Optional
import warnings
import weakref

import torch

from .color import NATIVE_PHASE16, NATIVE_RGB, NativeEndpoints
from .faithful import LearnedMidpoint, cast_fp16_checked, linear, resolve_checkpoint
from .native_geometry import (
    projection_levels,
    resize_endpoints,
    resize_endpoints_phase16,
)

_YUV_1080P_LEN = 1080 * 1920 * 3 // 2
_MAPPED_PTR_CACHE: dict[tuple[int, int], tuple[int, weakref.ref]] = {}
_MAPPED_PTR_LOCK = Lock()
_INFLIGHT_MAPPED_DESTS: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()


def _ceil64(n: int) -> int:
    return ((int(n) + 63) // 64) * 64


def _validate_native_hw(height: int, width: int) -> tuple[int, int, int, int]:
    """Validate dynamic SM89 output `(height, width)` -> `(h_out, w_out, h_pad, w_pad)`."""
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height < 128
        or width < 128
        or (height % 2) != 0
        or (width % 2) != 0
    ):
        raise ValueError(
            f"Native SM89 synthesis requires even dimensions >= 128x128, got {width}x{height}"
        )
    return height, width, _ceil64(height), _ceil64(width)


def _retain_mapped_dest(dest: torch.Tensor, device: torch.device) -> None:
    """Keep a mapped pinned-host `dest` strongly alive until its GPU write event completes."""
    if not (isinstance(dest, torch.Tensor) and not dest.is_cuda and dest.is_pinned()):
        return
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return
        ev = torch.cuda.Event(blocking=False)
        ev.record(torch.cuda.current_stream(device))
    with _MAPPED_PTR_LOCK:
        while _INFLIGHT_MAPPED_DESTS and _INFLIGHT_MAPPED_DESTS[0][0].query():
            _INFLIGHT_MAPPED_DESTS.popleft()
        _INFLIGHT_MAPPED_DESTS.append((ev, dest))


def prune_inflight_mapped_dests(*, synchronize: bool = False) -> None:
    """Prune (or optionally synchronize & release) retained direct-call mapped pinned destinations."""
    with _MAPPED_PTR_LOCK:
        if synchronize:
            while _INFLIGHT_MAPPED_DESTS:
                ev, _buf = _INFLIGHT_MAPPED_DESTS.popleft()
                ev.synchronize()
        else:
            while _INFLIGHT_MAPPED_DESTS and _INFLIGHT_MAPPED_DESTS[0][0].query():
                _INFLIGHT_MAPPED_DESTS.popleft()


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("native_projection.dll")))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.workspace_bytes.argtypes = [integer]
    lib.workspace_bytes.restype = ctypes.c_size_t
    lib.project_first.argtypes = [ptr] * 11 + [integer] * 4 + [ptr]
    lib.project_first.restype = integer
    lib.project.argtypes = [ptr] * 8 + [integer] * 5 + [ptr]
    lib.project.restype = integer
    return lib


@lru_cache(maxsize=2)
def _head_library(interleaved=False):
    name = (
        "native_projection_interleaved.dll"
        if interleaved
        else "native_projection_heads.dll"
    )
    lib = ctypes.CDLL(str(Path(__file__).with_name(name)))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.project_first_head.argtypes = [ptr] * 11 + [integer] * 4 + [ctypes.c_float, ptr]
    lib.project_first_head.restype = integer
    lib.project_head.argtypes = [ptr] * 8 + [integer] * 5 + [ctypes.c_float, ptr]
    lib.project_head.restype = integer
    if hasattr(lib, "project_first_head_hwc8"):
        lib.project_first_head_hwc8.argtypes = (
            [ptr] * 11 + [integer] * 4 + [ctypes.c_float, ptr]
        )
        lib.project_first_head_hwc8.restype = integer
    if hasattr(lib, "project_head_wide"):
        lib.project_head_wide.argtypes = (
            [ptr] * 8 + [integer] * 5 + [ctypes.c_float, ptr]
        )
        lib.project_head_wide.restype = integer
    return lib


def resolve_mapped_host_ptr(tensor: torch.Tensor, device: torch.device) -> int:
    """Resolve and verify a pinned host tensor's CUDA device-accessible pointer (weakref-guarded)."""
    if not isinstance(tensor, torch.Tensor) or tensor.is_cuda or not tensor.is_pinned():
        raise ValueError("Expected a pinned CPU torch.Tensor for mapped host pointer resolution")
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    host_ptr = int(tensor.data_ptr())
    key = (dev_idx, host_ptr)
    with _MAPPED_PTR_LOCK:
        entry = _MAPPED_PTR_CACHE.get(key)
        if entry is not None and entry[1]() is tensor:
            return entry[0]

    from .phaseB_tail_yuv import _library as _tail_lib

    out_ptr = ctypes.c_void_p(0)
    with torch.cuda.device(device):
        rc = _tail_lib().tail_yuv_resolve_host_ptr(
            ctypes.c_void_p(host_ptr), ctypes.byref(out_ptr)
        )
    if rc != 0 or not out_ptr.value:
        raise ValueError(
            f"Pinned host buffer 0x{host_ptr:x} could not be mapped to CUDA device {device} (CUDA error {rc})"
        )
    dev_ptr = int(out_ptr.value)
    with _MAPPED_PTR_LOCK:
        _MAPPED_PTR_CACHE[key] = (dev_ptr, weakref.ref(tensor))
    return dev_ptr


def validate_yuv_output_buffer(
    dest: torch.Tensor,
    bits: int,
    device: torch.device,
    *,
    height: int = 1080,
    width: int = 1920,
    verify_mapped: bool = True,
) -> tuple[bool, int]:
    """Validate a packed YUV420P8/P10 output tensor (CUDA or mapped pinned host).

    Returns `(is_pinned_host, dev_ptr)`. Rejects wrong type, shape, dtype, contiguity,
    alignment (<16B), wrong CUDA device, or non-pinned/unmappable host memory.
    """
    if bits not in (8, 10):
        raise ValueError(f"Expected 8- or 10-bit YUV output, got bits={bits!r}")
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
        or (height % 2) != 0
        or (width % 2) != 0
    ):
        raise ValueError(
            f"Expected positive even YUV output dimensions (height, width), got ({height!r}, {width!r})"
        )
    if not isinstance(dest, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor output buffer, got {type(dest).__name__}")
    expected_dtype = torch.uint8 if bits == 8 else torch.uint16
    expected_len = (height * width * 3) // 2
    if dest.ndim != 1 or dest.shape != (expected_len,):
        raise ValueError(
            f"Expected 1D YUV output buffer of shape ({expected_len},) for {width}x{height}, got {tuple(dest.shape)}"
        )
    if dest.dtype != expected_dtype:
        raise ValueError(
            f"Expected YUV output dtype {expected_dtype} for {bits}-bit, got {dest.dtype}"
        )
    if not dest.is_contiguous():
        raise ValueError("Expected contiguous 1D YUV output buffer")
    ptr = int(dest.data_ptr())
    if ptr % 16 != 0:
        raise ValueError(
            f"Expected 16-byte aligned YUV destination buffer, got 0x{ptr:x}"
        )
    if dest.is_cuda:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if dest.device.index != dev_idx:
            raise ValueError(
                f"Output buffer CUDA device mismatch: expected cuda:{dev_idx}, got {dest.device}"
            )
        return False, ptr
    if dest.device.type == "cpu" and dest.is_pinned():
        if verify_mapped and Path(__file__).with_name("tail_yuv_fused.dll").is_file():
            dev_ptr = resolve_mapped_host_ptr(dest, device)
            return True, dev_ptr
        return True, ptr
    raise ValueError(
        "Output buffer must reside on matching CUDA device or in pinned host memory"
    )


def scratch(tensor):
    h, w = tensor.shape[-2:]
    return torch.empty(
        _library().workspace_bytes(h * w), device=tensor.device, dtype=torch.uint8
    )


def project_first(
    rgb0,
    rgb1,
    feat0,
    feat1,
    flow0,
    flow1,
    metric0,
    metric1,
    *,
    workspace=None,
    head_slope=None,
    hwc8_image=False,
):
    """Return the 12-ch planar (or 16-ch HWC8) image and 128-ch warped feature bindings."""
    args = (rgb0, rgb1, feat0, feat1, flow0, flow1, metric0, metric1)
    if rgb0.ndim != 4 or not rgb0.is_cuda:
        raise ValueError("project_first requires planar CUDA tensors")
    h, w = rgb0.shape[-2:]
    if min(h, w) < 1 or 128 * h * w >= 2**31:
        raise ValueError("invalid projection dimensions")
    interleaved = feat0.is_contiguous(memory_format=torch.channels_last)
    feature_format = torch.channels_last if interleaved else torch.contiguous_format
    if interleaved and head_slope is None:
        raise ValueError("Interleaved features require a GridNet head slope")
    if hwc8_image and head_slope is None:
        raise ValueError("HWC8 image output requires a GridNet head slope")
    if hwc8_image and not interleaved:
        raise ValueError("HWC8 image output requires interleaved (channels_last) features")
    for i, (tensor, channels) in enumerate(
        zip(args, (3, 3, 64, 64, 2, 2, 1, 1), strict=True)
    ):
        if (
            tensor.shape != (1, channels, h, w)
            or tensor.device != rgb0.device
            or not tensor.is_contiguous(
                memory_format=feature_format if i in (2, 3) else torch.contiguous_format
            )
        ):
            raise ValueError("projection input shape, device or layout mismatch")
    if any(t.dtype != torch.float16 for t in args[:4]):
        raise TypeError("RGB and features must be FP16")
    for first, second in ((flow0, flow1), (metric0, metric1)):
        if (
            first.dtype not in (torch.float16, torch.float32)
            or first.dtype != second.dtype
        ):
            raise TypeError(
                "directional flow and metric pairs must have matching FP16 or FP32 types"
            )
    lib = _library()
    with torch.cuda.device(rgb0.device):
        stream = torch.cuda.current_stream(rgb0.device)
        for tensor in args:
            tensor.record_stream(stream)
        work = scratch(rgb0) if workspace is None else workspace
        if (
            work.dtype != torch.uint8
            or work.device != rgb0.device
            or not work.is_contiguous()
            or work.numel() < lib.workspace_bytes(h * w)
        ):
            raise ValueError("invalid projection workspace")
        work.record_stream(stream)
        if hwc8_image:
            image = torch.empty(
                (1, 16, h, w),
                device=rgb0.device,
                dtype=rgb0.dtype,
                memory_format=torch.channels_last,
            )
        else:
            image = rgb0.new_empty((1, 12, h, w))
        features = torch.empty(
            (1, 128, h, w),
            device=feat0.device,
            dtype=feat0.dtype,
            memory_format=feature_format,
        )
        if head_slope is None:
            project = lib.project_first
            extra = ()
        else:
            head_lib = _head_library(interleaved)
            project = (
                head_lib.project_first_head_hwc8
                if hwc8_image
                else head_lib.project_first_head
            )
            extra = (head_slope,)
        code = project(
            *(t.data_ptr() for t in args),
            work.data_ptr(),
            image.data_ptr(),
            features.data_ptr(),
            h,
            w,
            int(flow0.dtype == torch.float32),
            int(metric0.dtype == torch.float32),
            *extra,
            stream.cuda_stream,
        )
        if code:
            raise RuntimeError(f"native GMFSS projection CUDA error {code}")
    return image, features


def _project_level(
    first, second, flow0, flow1, metric0, metric1, work, head_slope=None
):
    """Project a prepared native feature level into GridNet's concatenated binding."""
    _, c, h, w = first.shape
    args = (first, second, flow0, flow1, metric0, metric1)
    if (
        first.ndim != 4
        or first.shape[0] != 1
        or c not in (128, 192)
        or min(h, w) < 1
        or 2 * c * h * w >= 2**31
        or first.shape != second.shape
        or first.dtype != torch.float16
        or second.dtype != first.dtype
    ):
        raise ValueError("unexpected native feature level")
    for tensor, channels in zip(args[2:], (2, 2, 1, 1), strict=True):
        if tensor.shape != (1, channels, h, w) or tensor.dtype not in (
            torch.float16,
            torch.float32,
        ):
            raise ValueError("invalid native flow or metric level")
    interleaved = first.is_contiguous(memory_format=torch.channels_last)
    feature_format = torch.channels_last if interleaved else torch.contiguous_format
    if interleaved and head_slope is None:
        raise ValueError("Interleaved features require a GridNet head slope")
    if (
        any(
            t.device != work.device
            or not t.is_contiguous(
                memory_format=feature_format if i < 2 else torch.contiguous_format
            )
            for i, t in enumerate(args)
        )
        or flow0.dtype != flow1.dtype
        or metric0.dtype != metric1.dtype
    ):
        raise ValueError(
            "projection requires matching directional types and contiguous device tensors"
        )
    stream = torch.cuda.current_stream(first.device)
    for tensor in args:
        tensor.record_stream(stream)
    out = torch.empty(
        (1, 2 * c, h, w),
        device=first.device,
        dtype=first.dtype,
        memory_format=feature_format,
    )
    with torch.cuda.device(first.device):
        if head_slope is None:
            project = _library().project
            extra = ()
        else:
            head_lib = _head_library(interleaved)
            project = (
                head_lib.project_head_wide
                if interleaved and hasattr(head_lib, "project_head_wide")
                else head_lib.project_head
            )
            extra = (head_slope,)
        code = project(
            *(t.data_ptr() for t in args),
            work.data_ptr(),
            out.data_ptr(),
            c,
            h,
            w,
            int(flow0.dtype == torch.float32),
            int(metric0.dtype == torch.float32),
            *extra,
            stream.cuda_stream,
        )
    if code:
        raise RuntimeError(f"native GMFSS projection CUDA error {code}")
    return out


def _pack_phase16_fallback(full):
    _, c, h, w = full.shape
    if c != 3 or (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(
            f"Expected [1, 3, even_H, even_W] tensor for phase16 pack, got {tuple(full.shape)}"
        )
    h1, w1 = h // 2, w // 2
    x = full.view(1, 3, h1, 2, w1, 2).permute(0, 2, 4, 3, 5, 1)
    out = torch.zeros((1, h1, w1, 4, 4), device=full.device, dtype=torch.float16)
    out[..., :3] = x.reshape(1, h1, w1, 4, 3)
    return out.reshape(1, h1, w1, 16).permute(0, 3, 1, 2)


def _motion_is_zero_trt(motion_engine) -> bool:
    """Detect whether `motion_engine` uses Zero-TRT SM89 backbone & upsampler."""
    explicit = getattr(motion_engine, "uses_zero_trt", None)
    if explicit is not None:
        return bool(explicit)
    inner = getattr(motion_engine, "model", None)
    if inner is None:
        return False
    backbone = getattr(inner, "backbone", None)
    upsampler = getattr(inner, "upsampler", None)
    if backbone is None or upsampler is None:
        return False
    # Reject any TensorRT engine/context/plan wrapper on backbone or upsampler.
    for comp in (backbone, upsampler):
        if getattr(comp, "engine", None) is not None or getattr(comp, "context", None) is not None:
            return False
        if getattr(comp, "plan", None) is not None:
            return False
    if hasattr(upsampler, "zero_trt") and not bool(upsampler.zero_trt):
        return False
    return True


class NativeMidpoint(LearnedMidpoint):
    input_dtype = torch.float32
    # The native YUV adapter consumes the padded GridNet tensor directly (or Phase C writes YUV directly).
    raw_grid_output = False

    def __init__(
        self,
        motion_engine,
        *,
        tuned=False,
        checkpoints: Optional[dict[str, Path]] = None,
        strict_phaseC: bool = False,
        height: int = 1080,
        width: int = 1920,
    ):
        h_out, w_out, h_pad, w_pad = _validate_native_hw(height, width)
        h1, w1 = h_pad // 2, w_pad // 2
        h2, w2 = h_pad // 4, w_pad // 4
        h3, w3 = h_pad // 8, w_pad // 8
        self.height = h_out
        self.width = w_out
        self.pad_height = h_pad
        self.pad_width = w_pad
        self.l1_size = (h1, w1)
        self.l2_size = (h2, w2)
        self.l3_size = (h3, w3)
        self.yuv_len = (h_out * w_out * 3) // 2

        size = (h_pad, w_pad)
        dev = torch.device("cuda", torch.cuda.current_device())
        root = Path(__file__).resolve().parent
        self._checkpoints = dict(checkpoints) if checkpoints is not None else {}

        def _ckpt(name: str) -> Path:
            path = self._checkpoints.get(name)
            return path if path is not None else resolve_checkpoint(name)

        stage = "fusion_native_fold"
        self.head_slopes = (None, None, None)
        self.cache_first_block = getattr(
            motion_engine, "use_fused_projections", False
        ) and hasattr(motion_engine, "first_state")
        has_tail_dll = (root / "tail_yuv_fused.dll").is_file()

        feature_engine = None
        fusion_engine = None
        metric = None
        self.uses_phaseC_gridnet = False

        # ------------------------------------------------------------------
        # 1. Phase C Zero-TRT SM89 Engines (ZERO .plan files, ZERO TensorRT)
        # ------------------------------------------------------------------
        if tuned and (root / "feature_l2_engine.dll").is_file():
            try:
                from .phaseB_feature import PhaseBFeatureEngine

                feature_engine = PhaseBFeatureEngine(
                    weights_path=_ckpt("feat_base.pkl"),
                    device=dev,
                    height=h1,
                    width=w1,
                )
            except (RuntimeError, ValueError, OSError, FileNotFoundError) as exc:
                if strict_phaseC:
                    raise RuntimeError(
                        f"GMFSS Phase C native initialization failed loading PhaseBFeatureEngine: {exc}"
                    ) from exc
                warnings.warn(
                    f"GMFSS failed to load PhaseBFeatureEngine, falling back: {exc}"
                )
                feature_engine = None

        if tuned and (root / "metric_l2_engine.dll").is_file():
            try:
                from .phaseB_metric import MetricL2Engine

                metric = MetricL2Engine(
                    weights_path=_ckpt("metric_base.pkl"),
                    device=dev,
                    height=h1,
                    width=w1,
                )
            except (RuntimeError, ValueError, OSError, FileNotFoundError) as exc:
                if strict_phaseC:
                    raise RuntimeError(
                        f"GMFSS Phase C native initialization failed loading MetricL2Engine: {exc}"
                    ) from exc
                warnings.warn(
                    f"GMFSS failed to load MetricL2Engine, falling back: {exc}"
                )
                metric = None

        if tuned and (root / "gridnet_l2_engine.dll").is_file():
            try:
                from .phaseC_gridnet import PhaseCGridNetEngine  # type: ignore[import-not-found]

                fusion_engine = PhaseCGridNetEngine(
                    weights_path=_ckpt("fusionnet_base.pkl"),
                    device=dev,
                    height=h_out,
                    width=w_out,
                )
                self.uses_phaseC_gridnet = True
            except (ImportError, RuntimeError, ValueError, OSError, FileNotFoundError) as exc:
                if strict_phaseC:
                    raise RuntimeError(
                        f"GMFSS Phase C native initialization failed loading PhaseCGridNetEngine: {exc}"
                    ) from exc
                warnings.warn(
                    f"GMFSS failed to load PhaseCGridNetEngine, falling back to TRT: {exc}"
                )
                fusion_engine = None
                self.uses_phaseC_gridnet = False

        if strict_phaseC and (feature_engine is None or metric is None or fusion_engine is None):
            raise RuntimeError(
                "GMFSS Phase C strict initialization failed: one or more native SM89 engines unavailable"
            )

        # ------------------------------------------------------------------
        # 2. Legacy Phase B / Phase A TRT fallback (only if Phase C DLLs missing)
        # ------------------------------------------------------------------
        if fusion_engine is None or feature_engine is None:
            from .build import engine_file

            plan = engine_file("fusion_native_heads", size)
            metadata = plan.with_suffix(".json")
            if (
                plan.is_file()
                and metadata.is_file()
                and (root / "native_projection_heads.dll").is_file()
            ):
                slopes = json.loads(metadata.read_text(encoding="utf8"))
                self.head_slopes = tuple(float(slopes[f"input{i}"]) for i in range(1, 4))
                stage = "fusion_native_heads"

            feature_candidates = (
                ("feature_native_phase16", "feature_native_interleaved")
                if tuned
                else ("feature_native_interleaved",)
            )
            fusion_candidates = (
                (
                    "fusion_phaseB",
                    "fusion_phaseB_s2",
                    "fusion_phaseB_s5_notail",
                    "fusion_native_phaseA",
                    "fusion_native_kernel",
                    "fusion_native_interleaved",
                )
                if tuned
                else ("fusion_native_interleaved",)
            )
            if tuned and fusion_engine is None and (root / "gridnet_up_plugin.dll").is_file():
                try:
                    from .phaseB_fusion_up import load_gridnet_up_plugin

                    load_gridnet_up_plugin()
                except (ImportError, RuntimeError, ValueError, OSError) as exc:
                    warnings.warn(f"GMFSS Phase B S2 plugin registration skipped: {exc}")

            if (
                self.cache_first_block
                and (stage == "fusion_native_heads" or self.uses_phaseC_gridnet)
                and (root / "native_projection_interleaved.dll").is_file()
            ):
                from .native_layout import InterleavedEngine

                def _probe_tail_yuv(target_dev):
                    from .phaseB_tail_yuv import _ensure_configured, _library as _tlib, load_tail_weights

                    _tlib()
                    _ensure_configured(target_dev)
                    load_tail_weights(resolve_checkpoint("fusionnet_base.pkl"), target_dev)

                def _load_interleaved(candidates, *, require_tail_dll=False):
                    present = [c for c in candidates if engine_file(c, size).is_file()]
                    for idx, cand in enumerate(present):
                        try:
                            eng = InterleavedEngine(cand, size)
                            if (
                                require_tail_dll
                                and len(eng.outs) == 1
                                and eng.outs[0][1] == (1, 64, h1, w1)
                            ):
                                if eng.outs[0][2] != torch.channels_last:
                                    raise ValueError(
                                        f"{cand} outputs (1,64,{h1},{w1}) in non-HWC8 format ({eng.outs[0][2]})"
                                    )
                                if not has_tail_dll:
                                    raise RuntimeError(
                                        f"{cand} outputs pre-tail features but tail_yuv_fused.dll is missing"
                                    )
                                _probe_tail_yuv(dev)
                            return eng
                        except (ImportError, RuntimeError, ValueError, OSError, AttributeError) as exc:
                            nxt = (
                                engine_file(present[idx + 1], size).name
                                if idx + 1 < len(present)
                                else "planar fallback"
                            )
                            warnings.warn(
                                f"GMFSS failed to load {engine_file(cand, size).name}, "
                                f"falling back to {nxt}: {exc}"
                            )
                    return None

                if feature_engine is None:
                    feature_engine = _load_interleaved(feature_candidates)
                if fusion_engine is None:
                    fu = _load_interleaved(fusion_candidates, require_tail_dll=True)
                    if feature_engine is not None and fu is not None:
                        fusion_engine = fu
                    else:
                        feature_engine = None
                        fusion_engine = None

        if metric is None:
            if (h1, w1) != (544, 960):
                raise RuntimeError(
                    f"Legacy NativeMetric TRT fallback only supports 1920x1080, got {w_out}x{h_out}"
                )
            from .native_metric import PLAN, NativeMetric

            if tuned:
                from .build import engine_file
                from .tuned_metric_geometry import pack_metric as tuned_pack_metric

                path = engine_file("metric_native_kernel", size)
                if path.is_file():
                    try:
                        metric = NativeMetric(path, packer=tuned_pack_metric)
                    except (RuntimeError, ValueError, OSError) as exc:
                        warnings.warn(
                            f"GMFSS failed to load {path.name}, falling back to {Path(PLAN).name}: {exc}"
                        )
                        metric = NativeMetric(PLAN, packer=tuned_pack_metric)
                else:
                    metric = NativeMetric(PLAN, packer=tuned_pack_metric)
            else:
                metric = NativeMetric()

        super().__init__(
            size,
            (h1, w1),
            motion_engine,
            metric_engine=metric,
            fusion_stage=stage,
            feature_engine=feature_engine,
            fusion_engine=fusion_engine,
            output_size=(h_out, w_out),
        )
        self.use_packed_scales = tuned and self.metric.use_fused_geometry
        self.geometry_device = self.metric.pixels.device
        self.use_fused_geometry = self.metric.use_fused_geometry
        self.feature_phase16 = (
            feature_engine is not None
            and getattr(feature_engine, "ins", None) is not None
            and feature_engine.ins[0][1] == (1, 16, h1, w1)
            and feature_engine.ins[0][2] == torch.channels_last
        )
        self.fusion_hwc8_image = (
            self.uses_phaseC_gridnet
            or (
                fusion_engine is not None
                and getattr(fusion_engine, "ins", None) is not None
                and fusion_engine.ins[0][1] == (1, 16, h1, w1)
                and fusion_engine.ins[0][2] == torch.channels_last
            )
        )
        self.fusion_tail_fused = (
            self.uses_phaseC_gridnet
            or (
                fusion_engine is not None
                and getattr(fusion_engine, "outs", None) is not None
                and len(fusion_engine.outs) == 1
                and fusion_engine.outs[0][1] == (1, 64, h1, w1)
                and fusion_engine.outs[0][2] == torch.channels_last
                and has_tail_dll
            )
        )
        self.uses_zero_trt = bool(
            self.uses_phaseC_gridnet
            and not hasattr(self.feature, "engine")
            and not hasattr(self.metric, "cnn")
            and _motion_is_zero_trt(self.flow)
        )
        if strict_phaseC and not self.uses_zero_trt:
            raise RuntimeError(
                "GMFSS Phase C strict initialization did not achieve Zero-TRT configuration"
            )
        self.supports_dynamic_dt = bool(
            getattr(self.fusion, "supports_dynamic_dt", False)
            if self.uses_phaseC_gridnet
            else True
        )
        self._rgb_tail_weights = None
        self._yuv_encoders: dict[tuple[int, str], object] = {}
        if self.use_fused_geometry:
            self.input_dtype = NATIVE_PHASE16 if self.feature_phase16 else NATIVE_RGB

    def _resolve_ckpt(self, name: str) -> Path:
        path = self._checkpoints.get(name)
        return path if path is not None else resolve_checkpoint(name)

    def make_yuv_encoder(self, bits, kernel="lanczos"):
        """Return the YUV output encoder matching the active fusion engine output contract."""
        key = (int(bits), str(kernel))
        enc = self._yuv_encoders.get(key)
        if enc is not None:
            return enc
        if self.fusion_tail_fused:
            from .phaseB_tail_yuv import FusedTailYUV

            enc = FusedTailYUV(
                bits,
                kernel,
                device=self.geometry_device,
                checkpoint_path=self._resolve_ckpt("fusionnet_base.pkl"),
                height=self.height,
                width=self.width,
            )
        else:
            from functools import partial
            from .native_color import pack_native_yuv

            enc = partial(pack_native_yuv, bits=bits, kernel=kernel)
        self._yuv_encoders[key] = enc
        return enc

    def _run_rgb_tail_fallback(self, tail_feat):
        """Fallback PyTorch PixelShuffle tail for direct RGB callers (raw_grid_output=False)."""
        import torch.nn.functional as F

        if self._rgb_tail_weights is None:
            sd = torch.load(
                self._resolve_ckpt("fusionnet_base.pkl"),
                map_location="cpu",
                weights_only=True,
            )
            dev = tail_feat.device
            self._rgb_tail_weights = (
                cast_fp16_checked(
                    sd["residual_model_tail.upsample.0.weight"],
                    "residual_model_tail.upsample.0.weight",
                    dev,
                ).contiguous(),
                cast_fp16_checked(
                    sd["residual_model_tail.upsample.0.bias"],
                    "residual_model_tail.upsample.0.bias",
                    dev,
                ).contiguous(),
                cast_fp16_checked(
                    sd["residual_model_tail.conv_last.weight"],
                    "residual_model_tail.conv_last.weight",
                    dev,
                ).contiguous(),
                cast_fp16_checked(
                    sd["residual_model_tail.conv_last.bias"],
                    "residual_model_tail.conv_last.bias",
                    dev,
                ).contiguous(),
            )
        up_w, up_b, last_w, last_b = self._rgb_tail_weights
        x = F.conv2d(tail_feat, up_w, up_b, padding=1)
        x = F.pixel_shuffle(x, 2)
        return F.conv2d(x, last_w, last_b, padding=1)

    def prepare(self, source):
        h_out, w_out = self.height, self.width
        h_pad, w_pad = self.pad_height, self.pad_width
        h1, w1 = self.l1_size
        normalized = None
        if isinstance(source, NativeEndpoints):
            full, rgb, normalized = source
            if self.feature_phase16 and full.shape != (1, 16, h1, w1):
                full = _pack_phase16_fallback(full)
        elif (
            source.shape == (1, 3, h_out, w_out)
            and source.dtype == torch.float32
            and source.is_contiguous()
            and source.device == self.geometry_device
            and self.use_fused_geometry
        ):
            if self.feature_phase16:
                full, rgb, normalized = resize_endpoints_phase16(source)
            else:
                full, rgb = resize_endpoints(source)
        else:
            clamped = source.float().clamp(0, 1)
            full = (
                clamped
                if clamped.shape[-2:] == (h_pad, w_pad)
                else linear(clamped, (h_pad, w_pad))
            )
            rgb = linear(full, (h1, w1)).half()
            full = full.half()
            if self.feature_phase16:
                full = _pack_phase16_fallback(full)
        backbone = getattr(getattr(self.flow, "model", None), "backbone", None)
        if normalized is not None and hasattr(backbone, "encode_normalized"):
            encoded = backbone.encode_normalized(normalized)
        else:
            encoded = self.flow.encode(rgb)
        endpoint = (rgb, *self.feature(full), *encoded)
        if self.cache_first_block:
            fine, coarse = endpoint[4:6]
            return (
                *endpoint,
                *self.flow.first_state(coarse, self.flow.coarse),
                *self.flow.first_state(fine, self.flow.fine),
            )
        return endpoint

    def run_shared(self, a, b):
        """Execute t-independent Motion (GMFlow) + MetricNet ONCE per source pair."""
        h1, w1 = self.l1_size
        if self.cache_first_block and len(a) == len(b) == 14:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]), (a[6:], b[6:]))
        elif self.cache_motion:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]))
        else:
            motion = self.flow(a[4], b[4])
        if isinstance(motion, (list, tuple)):
            motion = motion[0]
        if motion.shape != (2, 2, h1, w1):
            raise ValueError(
                f"native synthesis requires full bidirectional GMFlow at {h1}x{w1}, got {tuple(motion.shape)}"
            )
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        return (motion, m0, m1)

    def synthesize_at(
        self,
        a,
        b,
        shared,
        t: float = 0.5,
        *,
        dest: Optional[torch.Tensor] = None,
        bits: Optional[int] = None,
        kernel: str = "lanczos",
        d_t: Optional[torch.Tensor] = None,
    ):
        """Synthesize an arbitrary timestep `t` from `run_shared()` outputs `(motion, m0, m1)`.

        When `dest` is provided (contiguous 16B-aligned 1D CUDA or mapped pinned-host
        YUV420P8/P10 buffer), runs Track 1's fused Banded Projection + Winograd GridNet
        + chained Tail writing directly into `dest` and returns `dest`.
        """
        t_val = float(t)
        if d_t is None and (not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0):
            raise ValueError(f"Expected finite timestep t in [0, 1], got {t!r}")
        if d_t is not None:
            if (
                not isinstance(d_t, torch.Tensor)
                or not d_t.is_cuda
                or d_t.device != self.geometry_device
                or d_t.dtype != torch.float32
                or d_t.numel() != 1
            ):
                raise ValueError(
                    f"d_t must be a 1-element FP32 CUDA tensor on {self.geometry_device}"
                )
            with torch.cuda.device(self.geometry_device):
                if not torch.cuda.is_current_stream_capturing():
                    dt_scalar = float(d_t.detach().item())
                    if not math.isfinite(dt_scalar) or dt_scalar < 0.0 or dt_scalar > 1.0:
                        raise ValueError(
                            f"Expected finite device timestep d_t in [0, 1], got {dt_scalar!r}"
                        )

        if not isinstance(shared, (tuple, list)) or len(shared) != 3:
            raise ValueError("shared must be a 3-tuple (motion, m0, m1)")
        motion, m0, m1 = shared
        dev = self.geometry_device
        h1, w1 = self.l1_size
        h2, w2 = self.l2_size
        h3, w3 = self.l3_size
        if (
            not isinstance(motion, torch.Tensor)
            or not motion.is_cuda
            or motion.device != dev
            or motion.shape != (2, 2, h1, w1)
            or motion.dtype not in (torch.float16, torch.float32)
            or not motion.is_contiguous()
        ):
            raise ValueError(
                f"native synthesis requires contiguous FP16/FP32 CUDA motion of shape (2, 2, {h1}, {w1})"
            )
        for name, m in (("m0", m0), ("m1", m1)):
            if (
                not isinstance(m, torch.Tensor)
                or not m.is_cuda
                or m.device != dev
                or m.shape != (1, 1, h1, w1)
                or m.dtype not in (torch.float16, torch.float32)
                or not m.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous FP16/FP32 CUDA tensor of shape (1, 1, {h1}, {w1}) on {dev}"
                )
        if m0.dtype != m1.dtype:
            raise ValueError(
                f"MetricNet outputs m0 and m1 must have matching dtypes, got {m0.dtype} vs {m1.dtype}"
            )
        if len(a) < 4 or len(b) < 4:
            raise ValueError("Prepared endpoints must contain at least (rgb, f1, f2, f3)")
        expected_shapes = (
            (1, 3, h1, w1),
            (1, 64, h1, w1),
            (1, 128, h2, w2),
            (1, 192, h3, w3),
        )
        for idx, exp_shape in enumerate(expected_shapes):
            ta, tb = a[idx], b[idx]
            for label, t_ep in ((f"a[{idx}]", ta), (f"b[{idx}]", tb)):
                if (
                    not isinstance(t_ep, torch.Tensor)
                    or not t_ep.is_cuda
                    or t_ep.device != dev
                    or t_ep.shape != exp_shape
                    or t_ep.dtype != torch.float16
                ):
                    raise ValueError(
                        f"{label} must be an FP16 CUDA tensor of shape {exp_shape} on {dev}"
                    )
            if idx == 0:
                if not ta.is_contiguous() or not tb.is_contiguous():
                    raise ValueError("Endpoint RGB tensors a[0], b[0] must be contiguous")
            elif self.uses_phaseC_gridnet:
                for label, t_ep in ((f"a[{idx}]", ta), (f"b[{idx}]", tb)):
                    if not t_ep.is_contiguous(memory_format=torch.channels_last):
                        raise ValueError(f"{label} must be channels_last (NHWC) for Phase C GridNet")
                    if int(t_ep.data_ptr()) % 16 != 0:
                        raise ValueError(f"{label} must be 16-byte aligned for Phase C GridNet")

        dest_is_pinned = False
        if dest is not None:
            if bits is None:
                bits = 8 if dest.dtype == torch.uint8 else 10
            dest_is_pinned, _ = validate_yuv_output_buffer(
                dest,
                bits,
                self.geometry_device,
                height=self.height,
                width=self.width,
            )

        if self.uses_phaseC_gridnet:
            if dest is not None or (bits is not None and self.raw_grid_output):
                out_bits = int(bits) if bits is not None else (8 if dest.dtype == torch.uint8 else 10)
                if dest is None:
                    dest = torch.empty(
                        self.yuv_len,
                        device=self.geometry_device,
                        dtype=torch.uint8 if out_bits == 8 else torch.uint16,
                    )
                out = self.fusion.synthesize_yuv(
                    a[0], b[0],
                    a[1], b[1],
                    a[2], b[2],
                    a[3], b[3],
                    motion, m0, m1,
                    t_val,
                    dest=dest,
                    bits=out_bits,
                    kernel=kernel,
                    d_t=d_t,
                )
                if dest_is_pinned:
                    _retain_mapped_dest(dest, self.geometry_device)
                return out
            tail_feat = self.fusion.synthesize_tail_feat(
                a[0], b[0],
                a[1], b[1],
                a[2], b[2],
                a[3], b[3],
                motion, m0, m1,
                t_val,
                d_t=d_t,
            )
            if self.raw_grid_output:
                return tail_feat
            result = self._run_rgb_tail_fallback(tail_feat).clamp(0, 1)
            return (
                result
                if result.shape[-2:] == (self.height, self.width)
                else linear(result, (self.height, self.width))
            )

        # Legacy Phase B / TRT path (multi-factor enabled via projection_levels(..., t=t_val, d_t=d_t))
        work = scratch(a[0])
        levels_in = projection_levels(motion, m0, m1, t=t_val, d_t=d_t)
        image, first = project_first(
            a[0],
            b[0],
            a[1],
            b[1],
            *levels_in[0],
            workspace=work,
            head_slope=self.head_slopes[0],
            hwc8_image=self.fusion_hwc8_image,
        )
        levels = [first]
        for level in (2, 3):
            levels.append(
                _project_level(
                    a[level],
                    b[level],
                    *levels_in[level - 1],
                    work,
                    head_slope=self.head_slopes[level - 1],
                )
            )
        (result,) = self.fusion(image, *levels)
        if dest is not None:
            enc = self.make_yuv_encoder(bits, kernel)
            out = enc(result, dest=dest)
            if dest_is_pinned:
                _retain_mapped_dest(dest, self.geometry_device)
            return out
        if bits is not None and self.raw_grid_output:
            enc = self.make_yuv_encoder(bits, kernel)
            return enc(result)
        if self.raw_grid_output:
            return result
        if self.fusion_tail_fused:
            result = self._run_rgb_tail_fallback(result)
        result = result.clamp(0, 1)
        return (
            result
            if result.shape[-2:] == (self.height, self.width)
            else linear(result, (self.height, self.width))
        )

    def synthesize(
        self,
        a,
        b,
        motion,
        *,
        t: float = 0.5,
        dest: Optional[torch.Tensor] = None,
        bits: Optional[int] = None,
        kernel: str = "lanczos",
        d_t: Optional[torch.Tensor] = None,
    ):
        h1, w1 = self.l1_size
        if motion.shape != (2, 2, h1, w1):
            raise ValueError(
                f"native synthesis requires full bidirectional GMFlow at {h1}x{w1}, got {tuple(motion.shape)}"
            )
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        return self.synthesize_at(
            a, b, (motion, m0, m1), t=t, dest=dest, bits=bits, kernel=kernel, d_t=d_t
        )

    def __call__(
        self,
        a,
        b,
        *,
        t: float = 0.5,
        dest: Optional[torch.Tensor] = None,
        bits: Optional[int] = None,
        kernel: str = "lanczos",
        d_t: Optional[torch.Tensor] = None,
    ):
        shared = self.run_shared(a, b)
        return self.synthesize_at(
            a, b, shared, t=t, dest=dest, bits=bits, kernel=kernel, d_t=d_t
        )
