"""Use Ada's optical-flow accelerator to refine GMFlow at source resolution."""

import ctypes
from pathlib import Path
import weakref

import torch
import torch.nn.functional as F


class OpticalFlow:
    def __init__(self, width, height, hints=True):
        self.library = ctypes.CDLL(str(Path(__file__).with_name("optical_flow.dll")))
        ptr = ctypes.c_void_p
        self.library.create_flow.argtypes = [
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ptr),
        ]
        self.library.compute_flow.argtypes = [ptr] * 6
        self.library.close_flow.argtypes = [ptr]
        self.library.close_flow.restype = None
        self.handle = ptr()
        self.size = (height, width)
        self.hints = hints
        torch.cuda.current_stream()
        status = self.library.create_flow(
            width, height, hints, ctypes.byref(self.handle)
        )
        if status:
            raise RuntimeError(f"NVIDIA optical flow initialization failed ({status})")
        self._finalizer = weakref.finalize(self, self.library.close_flow, self.handle)

    def encode_hints(self, neural):
        if not self.hints:
            return None
        h, w = self.size
        oh, ow = neural.shape[-2:]
        hint = F.interpolate(
            neural.float(), (h // 4, w // 4), mode="bilinear", align_corners=False
        )
        hint[:, 0].mul_(32.0 * w / ow)
        hint[:, 1].mul_(32.0 * h / oh)
        return (
            hint.round_()
            .clamp_(-32768, 32767)
            .to(torch.int16)
            .permute(0, 2, 3, 1)
            .contiguous()
        )

    def output_buffer(self, device):
        h, w = self.size
        return torch.empty((2, h // 4, w // 4, 2), device=device, dtype=torch.int16)

    def execute_into(self, first, second, hint, params):
        stream = torch.cuda.current_stream()
        status = self.library.compute_flow(
            self.handle,
            first.data_ptr(),
            second.data_ptr(),
            hint.data_ptr() if hint is not None else None,
            params.data_ptr(),
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"NVIDIA optical flow execution failed ({status})")

    @staticmethod
    def vectors(params):
        return params.permute(0, 3, 1, 2).to(torch.float16) / 32

    def __call__(self, first, second, neural):
        params = self.output_buffer(first.device)
        self.execute_into(first, second, self.encode_hints(neural), params)
        return self.vectors(params)
