"""GMFSS Base inference retaining its two learned flow scales, feature warps and GridNet fusion."""
import torch
import torch.nn.functional as F

from .model import Engine, linear
from .projection import project_pair


class LearnedMidpoint:
    def __init__(self, size, motion_size, motion_engine, *, antialias=False, sharpen=False, fusion_stage="fusion", metric_engine=None, feature_engine=None, fusion_engine=None):
        self.size = size
        self.motion_size = motion_size
        self.flow = motion_engine
        self.cache_motion = hasattr(motion_engine, "from_features")
        self.feature = Engine("feature", size) if feature_engine is None else feature_engine
        self.metric = Engine("metric", size) if metric_engine is None else metric_engine
        self.fusion = Engine(fusion_stage, size) if fusion_engine is None else fusion_engine
        self.antialias = antialias
        self.sharpen = sharpen

    def prepare(self, source):
        # The stock player resamples to a multiple of 64 before feature extraction.
        full = linear(source.clamp(0, 1), (1088, 1920))
        if self.antialias:
            image = F.interpolate(
                full.float(), size=self.size, mode="bicubic", align_corners=False, antialias=True
            ).clamp_(0, 1).half()
            motion = linear(linear(full, (544, 960)), self.motion_size)
        else:
            image = full if self.size == (1088, 1920) else linear(full, self.size)
            motion = None
        rgb = linear(image, (self.size[0] // 2, self.size[1] // 2))
        if motion is None:
            motion = rgb if self.motion_size == rgb.shape[-2:] else linear(full, self.motion_size)
        encoded = self.flow.encode(motion) if self.cache_motion else (motion,)
        return (rgb, *self.feature(image), *encoded)

    def __call__(self, a, b):
        if self.cache_motion:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]))
        else:
            motion = self.flow(a[4], b[4])
        if isinstance(motion, (list, tuple)):
            motion = motion[0]
        h, w = a[0].shape[-2:]
        if (h, w) != self.motion_size:
            motion = linear(motion, (h, w))
            motion[:, 0].mul_(w / self.motion_size[1])
            motion[:, 1].mul_(h / self.motion_size[0])
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        levels = []
        for level, (f0, f1) in enumerate(zip(a[1:4], b[1:4])):
            if level == 0:
                # Image and first-level features use the same splat denominator.
                f0 = torch.cat((a[0], f0), 1)
                f1 = torch.cat((b[0], f1), 1)
                flow0, flow1 = forward * .5, backward * .5
                weight0, weight1 = m0 * .5, m1 * .5
            else:
                scale = .5 ** (level + 1)
                dims = f0.shape[-2:]
                flow0, flow1 = linear(forward, dims) * scale, linear(backward, dims) * scale
                weight0, weight1 = linear(m0, dims) * .5, linear(m1, dims) * .5
            projected = project_pair(f0, f1, flow0, flow1, weight0, weight1)
            if level == 0:
                past, future = projected.chunk(2, dim=1)
                image = torch.cat((a[0], past[:, :3], future[:, :3], b[0]), dim=1)
                projected = torch.cat((past[:, 3:], future[:, 3:]), dim=1)
            levels.append(projected)
        result, = self.fusion(image, *levels)
        result = result.clamp(0, 1)
        if self.sharpen:
            return F.interpolate(result, size=(1080, 1920), mode="bicubic", align_corners=False).clamp_(0, 1)
        return linear(result, (1080, 1920))


class LearnedGraph:
    """Capture the original neural path and reuse the preceding endpoint's features."""
    def __init__(self, model, decode, encode):
        self.model = model
        self.decode = decode
        self.encode = encode
        self.ready = False
        self.eager = False
        self.last = None

    def _capture(self, first, second):
        stream = torch.cuda.current_stream()
        self.input = first.to(stream.device, non_blocking=True)
        left = self.model.prepare(self.decode(self.input))
        right = self.model.prepare(self.decode(second.to(stream.device, non_blocking=True)))
        self.encode(self.model(left, right))
        stream.synchronize()
        del left, right
        self.prepare = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prepare, stream=stream, capture_error_mode="thread_local"):
            self.b = self.model.prepare(self.decode(self.input))
        self.a = tuple(torch.empty_like(buf) for buf in self.b)
        self.advance = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.advance, stream=stream, capture_error_mode="thread_local"):
            for dst, src in zip(self.a, self.b):
                dst.copy_(src)
        self.finish = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.finish, stream=stream, capture_error_mode="thread_local"):
            self.output = self.encode(self.model(self.a, self.b))
        self.ready = True

    def __call__(self, first, second):
        if not (self.ready or self.eager):
            try:
                self._capture(first, second)
            except RuntimeError as exc:
                import warnings
                warnings.warn(f"GMFSS learned CUDA graph unavailable, using eager inference: {exc}")
                self.eager = True
                for name in ("input", "a", "b", "prepare", "advance", "finish", "output"):
                    self.__dict__.pop(name, None)
        if self.eager:
            device = torch.cuda.current_device()
            a = self.last if first is None else self.model.prepare(self.decode(first.to(device, non_blocking=True)))
            b = self.model.prepare(self.decode(second.to(device, non_blocking=True)))
            self.last = b
            return self.encode(self.model(a, b))
        if first is not None:
            self.input.copy_(first, non_blocking=True)
            self.prepare.replay()
        self.advance.replay()
        self.input.copy_(second, non_blocking=True)
        self.prepare.replay()
        self.finish.replay()
        return self.output


def make_learned_model(profile):
    from .full_flow import FullFlow
    if profile in ("native", "native-kernel"):
        from .build import cache_dir
        cache = cache_dir()
        from pathlib import Path as _Path

        has_mask = any(
            (cache / name).is_file()
            for name in ("mask_native_hwc8_1920x1088.plan", "mask.plan")
        )
        has_phaseb_enc = (
            (cache / "encoder1_phaseB_nhwc.plan").is_file()
            and _Path(__file__).with_name("encoder_in_plugin.dll").is_file()
        )
        has_encoder = has_phaseb_enc or any(
            (cache / name).is_file()
            for name in ("encoder1_kernel.plan", "encoder1.plan")
        )
        if has_mask and has_encoder and all((cache / name).is_file() for name in (
            "fusion_native_fold_1920x1088.plan", "metric_native_cnn_1920x1088.plan",
        )):
            from .native_flow import NativeFlow
            from .native_synthesis import NativeMidpoint
            device = torch.cuda.current_device()
            if profile == "native-kernel" and torch.cuda.get_device_capability(device) == (8, 9):
                from .folded_flow import FoldedFlow
                return NativeMidpoint(FoldedFlow(cache, device), tuned=True)
            return NativeMidpoint(NativeFlow(cache, device))
        return LearnedMidpoint((1088, 1920), (544, 960), FullFlow(device=torch.cuda.current_device()))
    if profile != "playback":
        raise ValueError(f"Unknown GMFSS Base playback profile {profile!r}")
    motion_size = (320, 576)
    motion = FullFlow(device=torch.cuda.current_device(), size=motion_size)
    return LearnedMidpoint((648, 1152), motion_size, motion,
                           antialias=True, sharpen=True)
