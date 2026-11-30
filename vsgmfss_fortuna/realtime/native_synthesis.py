"""Native GMFSS Base synthesis with direct projection into GridNet input layouts."""

import ctypes
import json
import warnings
from functools import lru_cache
from pathlib import Path

from .build import engine_file

import torch
from vsgmfss_fortuna.realtime.faithful import LearnedMidpoint
from vsgmfss_fortuna.realtime.model import linear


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
        tuple(first.shape) not in ((1, 128, 272, 480), (1, 192, 136, 240))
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


from .color import NATIVE_PHASE16, NATIVE_RGB, NativeEndpoints
from .native_metric import NativeMetric
from .native_geometry import (
    projection_levels,
    resize_endpoints,
    resize_endpoints_phase16,
)


def _pack_phase16_fallback(full):
    x = full.view(1, 3, 544, 2, 960, 2).permute(0, 2, 4, 3, 5, 1)
    out = torch.zeros((1, 544, 960, 4, 4), device=full.device, dtype=torch.float16)
    out[..., :3] = x.reshape(1, 544, 960, 4, 3)
    return out.reshape(1, 544, 960, 16).permute(0, 3, 1, 2)


class NativeMidpoint(LearnedMidpoint):
    input_dtype = torch.float32
    # The native YUV adapter consumes the padded GridNet tensor directly.
    raw_grid_output = False

    def __init__(self, motion_engine, *, tuned=False):
        stage = "fusion_native_fold"
        self.head_slopes = (None, None, None)
        plan = engine_file("fusion_native_heads", (1088, 1920))
        metadata = plan.with_suffix(".json")
        if (
            plan.is_file()
            and metadata.is_file()
            and Path(__file__).with_name("native_projection_heads.dll").is_file()
        ):
            slopes = json.loads(metadata.read_text(encoding="utf8"))
            self.head_slopes = tuple(float(slopes[f"input{i}"]) for i in range(1, 4))
            stage = "fusion_native_heads"
        size = (1088, 1920)
        self.cache_first_block = getattr(
            motion_engine, "use_fused_projections", False
        ) and hasattr(motion_engine, "first_state")
        feature_engine = fusion_engine = None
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
        has_tail_dll = Path(__file__).with_name("tail_yuv_fused.dll").is_file()
        if tuned and Path(__file__).with_name("gridnet_up_plugin.dll").is_file():
            try:
                from .phaseB_fusion_up import load_gridnet_up_plugin

                load_gridnet_up_plugin()
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                warnings.warn(f"GMFSS Phase B S2 plugin registration skipped: {exc}")
        if (
            self.cache_first_block
            and stage == "fusion_native_heads"
            and Path(__file__).with_name("native_projection_interleaved.dll").is_file()
        ):
            from .native_layout import InterleavedEngine

            def _probe_tail_yuv(dev):
                from .. import model_dir
                from .phaseB_tail_yuv import _ensure_configured, _library, load_tail_weights

                _library()
                _ensure_configured(dev)
                load_tail_weights(Path(model_dir) / "fusionnet_base.pkl", dev)

            def _load_interleaved(candidates, *, require_tail_dll=False):
                present = [c for c in candidates if engine_file(c, size).is_file()]
                dev = torch.device("cuda", torch.cuda.current_device())
                for idx, cand in enumerate(present):
                    try:
                        eng = InterleavedEngine(cand, size)
                        if (
                            require_tail_dll
                            and len(eng.outs) == 1
                            and eng.outs[0][1] == (1, 64, 544, 960)
                        ):
                            if eng.outs[0][2] != torch.channels_last:
                                raise ValueError(
                                    f"{cand} outputs (1,64,544,960) in non-HWC8 format ({eng.outs[0][2]})"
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

            fe = None
            if tuned and Path(__file__).with_name("feature_l2_engine.dll").is_file():
                try:
                    from .. import model_dir
                    from .phaseB_feature import PhaseBFeatureEngine

                    fe = PhaseBFeatureEngine(
                        weights_path=Path(model_dir) / "feat_base.pkl",
                        device=torch.cuda.current_device(),
                    )
                except (RuntimeError, ValueError, OSError) as exc:
                    warnings.warn(
                        f"GMFSS failed to load Phase B S3B PhaseBFeatureEngine, "
                        f"falling back to TRT feature engine: {exc}"
                    )
                    fe = None
            if fe is None:
                fe = _load_interleaved(feature_candidates)
            fu = _load_interleaved(fusion_candidates, require_tail_dll=True)
            if fe is not None and fu is not None:
                feature_engine, fusion_engine = fe, fu
        metric = None
        if tuned and Path(__file__).with_name("metric_l2_engine.dll").is_file():
            try:
                from .. import model_dir
                from .phaseB_metric import MetricL2Engine

                metric = MetricL2Engine(
                    weights_path=Path(model_dir) / "metric_base.pkl",
                    device=torch.cuda.current_device(),
                )
            except (RuntimeError, ValueError, OSError) as exc:
                warnings.warn(
                    f"GMFSS failed to load Phase B S1 MetricL2Engine, "
                    f"falling back to TRT metric engine: {exc}"
                )
                metric = None
        if metric is None:
            if tuned:
                from .tuned_metric_geometry import pack_metric
                from .native_metric import PLAN
                path = engine_file("metric_native_kernel", size)
                if path.is_file():
                    try:
                        metric = NativeMetric(path, packer=pack_metric)
                    except (RuntimeError, ValueError, OSError) as exc:
                        warnings.warn(
                            f"GMFSS failed to load {path.name}, falling back to {Path(PLAN).name}: {exc}"
                        )
                        metric = NativeMetric(PLAN, packer=pack_metric)
                else:
                    metric = NativeMetric(PLAN, packer=pack_metric)
            else:
                metric = NativeMetric()
        super().__init__(
            size,
            (544, 960),
            motion_engine,
            metric_engine=metric,
            fusion_stage=stage,
            feature_engine=feature_engine,
            fusion_engine=fusion_engine,
        )
        self.use_packed_scales = tuned and self.metric.use_fused_geometry
        self.geometry_device = self.metric.pixels.device
        self.use_fused_geometry = self.metric.use_fused_geometry
        self.feature_phase16 = (
            feature_engine is not None
            and feature_engine.ins[0][1] == (1, 16, 544, 960)
            and feature_engine.ins[0][2] == torch.channels_last
        )
        self.fusion_hwc8_image = (
            fusion_engine is not None
            and fusion_engine.ins[0][1] == (1, 16, 544, 960)
            and fusion_engine.ins[0][2] == torch.channels_last
        )
        self.fusion_tail_fused = (
            fusion_engine is not None
            and len(fusion_engine.outs) == 1
            and fusion_engine.outs[0][1] == (1, 64, 544, 960)
            and fusion_engine.outs[0][2] == torch.channels_last
            and has_tail_dll
        )
        self._rgb_tail_weights = None
        if self.use_fused_geometry:
            self.input_dtype = NATIVE_PHASE16 if self.feature_phase16 else NATIVE_RGB

    def make_yuv_encoder(self, bits, kernel="lanczos"):
        """Return the YUV output encoder matching the active fusion engine output contract."""
        if self.fusion_tail_fused:
            from .. import model_dir
            from .phaseB_tail_yuv import FusedTailYUV

            return FusedTailYUV(
                bits,
                kernel,
                device=self.geometry_device,
                checkpoint_path=Path(model_dir) / "fusionnet_base.pkl",
            )
        from functools import partial
        from .native_color import pack_native_yuv

        return partial(pack_native_yuv, bits=bits, kernel=kernel)

    def _run_rgb_tail_fallback(self, tail_feat):
        """Fallback PyTorch PixelShuffle tail for direct RGB callers (raw_grid_output=False)."""
        import torch.nn.functional as F

        if self._rgb_tail_weights is None:
            from .. import model_dir

            sd = torch.load(
                Path(model_dir) / "fusionnet_base.pkl",
                map_location="cpu",
                weights_only=True,
            )
            dev = tail_feat.device
            self._rgb_tail_weights = (
                sd["residual_model_tail.upsample.0.weight"].to(device=dev, dtype=torch.float16).contiguous(),
                sd["residual_model_tail.upsample.0.bias"].to(device=dev, dtype=torch.float16).contiguous(),
                sd["residual_model_tail.conv_last.weight"].to(device=dev, dtype=torch.float16).contiguous(),
                sd["residual_model_tail.conv_last.bias"].to(device=dev, dtype=torch.float16).contiguous(),
            )
        up_w, up_b, last_w, last_b = self._rgb_tail_weights
        x = F.conv2d(tail_feat, up_w, up_b, padding=1)
        x = F.pixel_shuffle(x, 2)
        return F.conv2d(x, last_w, last_b, padding=1)

    def prepare(self, source):
        normalized = None
        if isinstance(source, NativeEndpoints):
            full, rgb, normalized = source
            if self.feature_phase16 and full.shape != (1, 16, 544, 960):
                full = _pack_phase16_fallback(full)
        elif (
            source.shape == (1, 3, 1080, 1920)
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
            full = linear(source.float().clamp(0, 1), (1088, 1920))
            rgb = linear(full, (544, 960)).half()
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

    def __call__(self, a, b):
        if self.cache_first_block and len(a) == len(b) == 14:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]), (a[6:], b[6:]))
        elif self.cache_motion:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]))
        else:
            motion = self.flow(a[4], b[4])
        if isinstance(motion, (list, tuple)):
            motion = motion[0]
        return self.synthesize(a, b, motion)

    def synthesize(self, a, b, motion):
        if motion.shape != (2, 2, 544, 960):
            raise ValueError(
                "native synthesis requires full bidirectional GMFlow at 544x960"
            )
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        work = scratch(a[0])
        levels_in = None
        if self.use_packed_scales and all(v.is_contiguous() for v in (motion, m0, m1)):
            levels_in = projection_levels(motion, m0, m1)
            first_inputs = levels_in[0]
        else:
            first_inputs = (*(motion * 0.5).chunk(2), m0 * 0.5, m1 * 0.5)
        image, first = project_first(
            a[0],
            b[0],
            a[1],
            b[1],
            *first_inputs,
            workspace=work,
            head_slope=self.head_slopes[0],
            hwc8_image=self.fusion_hwc8_image,
        )
        levels = [first]
        for level in (2, 3):
            if levels_in is None:
                dims = a[level].shape[-2:]
                flow = linear(motion, dims).mul_(0.5**level)
                inputs = (
                    *flow.chunk(2),
                    linear(m0, dims).mul_(0.5),
                    linear(m1, dims).mul_(0.5),
                )
            else:
                inputs = levels_in[level - 1]
            levels.append(
                _project_level(
                    a[level],
                    b[level],
                    *inputs,
                    work,
                    head_slope=self.head_slopes[level - 1],
                )
            )
        (result,) = self.fusion(image, *levels)
        if self.raw_grid_output:
            return result
        if self.fusion_tail_fused:
            result = self._run_rgb_tail_fallback(result)
        return linear(result.clamp(0, 1), (1080, 1920))
