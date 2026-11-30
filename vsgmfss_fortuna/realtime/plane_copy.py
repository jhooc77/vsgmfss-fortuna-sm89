import ctypes
import torch
import vapoursynth as vs
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_copy():
    if not hasattr(
        vs.core, "create_video_frame"
    ) or torch.backends.cpu.get_cpu_capability() not in ("AVX2", "AVX512", "AMX"):
        return None
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("plane_copy.dll")))
    except OSError:
        return None
    f = lib.copy_420
    f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 5 + [ctypes.c_int]
    f.restype = None
    return f


def transfer(fn, address, frame, unpack):
    ptr = frame.get_write_ptr if unpack else frame.get_read_ptr
    fn(
        address,
        ptr(0),
        ptr(1),
        ptr(2),
        frame.get_stride(0),
        frame.get_stride(1),
        frame.get_stride(2),
        frame.width * frame.format.bytes_per_sample,
        frame.height,
        int(unpack),
    )
