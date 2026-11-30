"""Replay fixed-shape GPU work on one locked playback stream."""

import warnings
import torch
from .model import Frame


class PlaybackGraph:
    def __init__(self, model, decode, encode):
        self.model = model
        self.decode = decode
        self.encode = encode
        self.ready = False
        self.disabled = False
        self.last = None

    @staticmethod
    def tensors(f):
        return (
            f.source,
            f.luma,
            f.spectrum,
            f.detail,
            f.motion_input,
            f.rgb,
            *f.features,
        )

    def initialize(self, first, second):
        stream = torch.cuda.current_stream()
        self.input = first.to(stream.device, non_blocking=True)
        warm_a = self.model.prepare(self.decode(self.input))
        warm_b = self.model.prepare(
            self.decode(second.to(stream.device, non_blocking=True))
        )
        (neural,) = self.model.flow(warm_a.motion_input, warm_b.motion_input)
        flow = self.model.optical(warm_a.luma, warm_b.luma, neural)
        self.encode(self.model.synthesize(warm_a, warm_b, flow))
        stream.synchronize()
        del warm_a, warm_b

        self.prepare = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.prepare, stream=stream, capture_error_mode="thread_local"
        ):
            self.b = self.model.prepare(self.decode(self.input))
        vals = [torch.empty_like(t) for t in self.tensors(self.b)]
        self.a = Frame(*vals[:6], vals[6:])
        self.advance = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.advance, stream=stream, capture_error_mode="thread_local"
        ):
            for dst, src in zip(self.tensors(self.a), self.tensors(self.b)):
                dst.copy_(src)
        # Hardware optical flow runs outside stream capture. Its result has stable storage.
        optical = self.model.optical
        self.params = optical.output_buffer(self.input.device)
        self.predict = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.predict, stream=stream, capture_error_mode="thread_local"
        ):
            (neural,) = self.model.flow(self.a.motion_input, self.b.motion_input)
            self.hint = optical.encode_hints(neural)
        self.finish = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.finish, stream=stream, capture_error_mode="thread_local"
        ):
            self.output = self.encode(
                self.model.synthesize(self.a, self.b, optical.vectors(self.params))
            )
        self.ready = True

    def __call__(self, first, second):
        if not self.ready and not self.disabled:
            try:
                self.initialize(first, second)
            except RuntimeError as e:
                warnings.warn(
                    f"GMFSS CUDA graph unavailable, using eager playback: {e}",
                    RuntimeWarning,
                )
                self.disabled = True
                for name in (
                    "input",
                    "a",
                    "b",
                    "prepare",
                    "advance",
                    "finish",
                    "params",
                    "predict",
                    "hint",
                    "output",
                ):
                    self.__dict__.pop(name, None)
        if self.disabled:
            dev = torch.cuda.current_device()
            a = (
                self.last
                if first is None
                else self.model.prepare(self.decode(first.to(dev, non_blocking=True)))
            )
            b = self.model.prepare(self.decode(second.to(dev, non_blocking=True)))
            self.last = b
            return self.encode(self.model(a, b))
        if first is not None:
            self.input.copy_(first, non_blocking=True)
            self.prepare.replay()
        self.advance.replay()
        self.input.copy_(second, non_blocking=True)
        self.prepare.replay()
        self.predict.replay()
        self.model.optical.execute_into(
            self.a.luma, self.b.luma, self.hint, self.params
        )
        self.finish.replay()
        return self.output
