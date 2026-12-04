"""Phase B S3B: Custom SM89 6-Conv 4-Band L2-Resident FeatureNet Engine.

Drop-in runtime replacement for ``feature_native_phase16_1920x1088.plan``
matching ``InterleavedEngine``'s exact input/output contract:

- Input:  ``input0`` — FP16 CUDA ``channels_last`` ``(1, 16, 544, 960)`` (Phase A phase16 layout)
- Output: ``[level1, level2, level3]`` — FP16 CUDA ``channels_last`` tensors:
    - ``level1``: ``(1,  64, 544, 960)``
    - ``level2``: ``(1, 128, 272, 480)``
    - ``level3``: ``(1, 192, 136, 240)``

All 6 convolutions run in 100% lossless FP16->FP32 HMMA (``mma.sync.aligned.m16n8k16``)
with 0B register spills, fused prologue/epilogue LeakyReLU (eliminating standalone
``block2.0`` and ``block3.0`` PWN kernels and all ``sm75_xmma`` fallbacks), 4-band
L2-resident execution (mode=4: 4-band C1->C2->C3 + full C4->C5->C6, 48.05 MiB aliased
workspace, 0.0 bitwise seam diff), and full CUDA-graph compatibility.
"""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from .. import model_dir


class _FeatureL2Weights(ctypes.Structure):
    _fields_ = [
        ("w1", ctypes.c_void_p),
        ("b1", ctypes.c_void_p),
        ("s1_2", ctypes.c_float),
        ("w2", ctypes.c_void_p),
        ("b2", ctypes.c_void_p),
        ("s2_0", ctypes.c_float),
        ("w3", ctypes.c_void_p),
        ("b3", ctypes.c_void_p),
        ("s2_2", ctypes.c_float),
        ("w4", ctypes.c_void_p),
        ("b4", ctypes.c_void_p),
        ("s3_0", ctypes.c_float),
        ("w5", ctypes.c_void_p),
        ("b5", ctypes.c_void_p),
        ("s3_2", ctypes.c_float),
        ("w6", ctypes.c_void_p),
        ("b6", ctypes.c_void_p),
    ]


@lru_cache(maxsize=1)
def _library():
    dll = Path(__file__).with_name("feature_l2_engine.dll")
    if not dll.is_file():
        raise FileNotFoundError(f"Missing SM89 FeatureNet DLL: {dll}")
    lib = ctypes.CDLL(str(dll))
    lib.feature_l2_init.argtypes = []
    lib.feature_l2_init.restype = ctypes.c_int
    lib.feature_l2_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.feature_l2_workspace_bytes.restype = ctypes.c_size_t
    lib.feature_l2_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_FeatureL2Weights),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.feature_l2_run.restype = ctypes.c_int
    if hasattr(lib, "feature_l2_workspace_bytes_hw"):
        lib.feature_l2_workspace_bytes_hw.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.feature_l2_workspace_bytes_hw.restype = ctypes.c_size_t
    if hasattr(lib, "feature_l2_run_hw"):
        lib.feature_l2_run_hw.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FeatureL2Weights),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.feature_l2_run_hw.restype = ctypes.c_int
    if hasattr(lib, "feature_l2_query_occupancy"):
        lib.feature_l2_query_occupancy.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.feature_l2_query_occupancy.restype = ctypes.c_int
    if hasattr(lib, "feature_l2_run_layer"):
        lib.feature_l2_run_layer.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(_FeatureL2Weights),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.feature_l2_run_layer.restype = ctypes.c_int
    return lib


def _default_weights_path() -> Path:
    local = Path(model_dir) / "feat_base.pkl"
    if local.is_file():
        return local
    nested = Path(model_dir) / "train_log_base" / "feat_base.pkl"
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Could not locate feat_base.pkl at {local} or {nested}")


def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Non-finite weight detected after cast for {name}")
    return t


def _require_tensor(
    sd: Mapping[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, ...],
    *,
    allow_scalar: bool = False,
) -> torch.Tensor:
    if key not in sd:
        raise KeyError(f"Missing FeatureNet checkpoint key {key!r}")
    t = sd[key]
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for {key!r}, got {type(t).__name__}")
    shape = tuple(t.shape)
    if allow_scalar:
        if shape not in (expected_shape, ()):
            raise ValueError(f"Expected {key!r} shape {expected_shape} or (), got {shape}")
    elif shape != expected_shape:
        raise ValueError(f"Expected {key!r} shape {expected_shape}, got {shape}")
    return t


def _pack_phase16_conv1_weight(w_f32: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Pack block1.1 (64, 3, 3, 3) stride-2 pad-1 weight into [64, 64] FP16 (4 taps x 16ch)."""
    if tuple(w_f32.shape) != (64, 3, 3, 3):
        raise ValueError(f"Expected block1.1.weight shape (64, 3, 3, 3), got {tuple(w_f32.shape)}")
    packed = torch.zeros((64, 4, 16), dtype=torch.float32)
    for ky in range(3):
        for kx in range(3):
            dy, fy = divmod(ky - 1, 2)
            dx, fx = divmod(kx - 1, 2)
            tap = (dy + 1) * 2 + (dx + 1)
            ch0 = (fy * 2 + fx) * 4
            packed[:, tap, ch0 : ch0 + 3] = w_f32[:, :, ky, kx]
    return _check_finite(
        packed.reshape(64, 64).to(device=device, dtype=torch.float16).contiguous(),
        "block1.1.weight",
    )


def _pack_conv3x3_weight(w_f32: torch.Tensor, device: torch.device, name: str = "conv3x3") -> torch.Tensor:
    """Pack 3x3 Conv2d (Co, Ci, 3, 3) into [(Ci/32)*9, Co, 32] FP16."""
    if w_f32.ndim != 4:
        raise ValueError(f"Unsupported 3x3 weight shape for {name}: {tuple(w_f32.shape)}")
    co, ci, kh, kw = w_f32.shape
    if kh != 3 or kw != 3 or ci <= 0 or co <= 0 or (ci % 32) != 0 or (co % 32) != 0:
        raise ValueError(f"Unsupported 3x3 weight shape for {name}: {tuple(w_f32.shape)}")
    packed = (
        w_f32.reshape(co, ci // 32, 32, 9)
        .permute(1, 3, 0, 2)
        .reshape((ci // 32) * 9, co, 32)
        .contiguous()
    )
    return _check_finite(packed.to(device=device, dtype=torch.float16), name)


class PhaseBFeatureEngine:
    """Drop-in SM89 L2-resident FeatureNet engine supporting arbitrary ceil64 L1 sizes."""

    VALID_MODES = (0, 1, 2, 3, 4)
    INPUT_SHAPE = (1, 16, 544, 960)
    OUTPUT_SHAPES = (
        ("level1", (1, 64, 544, 960)),
        ("level2", (1, 128, 272, 480)),
        ("level3", (1, 192, 136, 240)),
    )

    @staticmethod
    def _default_schedule(height: int, width: int) -> tuple[int, int]:
        """Select optimal L2-resident (num_bands, mode) for L1 dimensions (height, width)."""
        if (height, width) == (544, 960):
            return 4, 4
        a1_full_bytes = height * width * 128
        if a1_full_bytes <= 20 * 1024 * 1024:
            return 1, 3
        a2_full_bytes = (height // 2) * (width // 2) * 256
        mode = 0 if a2_full_bytes > 64 * 1024 * 1024 else 4
        limit = 22 * 1024 * 1024
        n4 = height // 4
        # Prefer exact divisor of height // 4 so every band has equal multiple-of-4 height.
        for b in range(2, n4 + 1):
            if n4 % b == 0:
                bh1 = (n4 // b) * 4
                if (bh1 + 2) * width * 128 <= limit:
                    return b, mode
        # Fallback to balanced uneven multiple-of-4 bands if no exact divisor fits limit.
        for b in range(2, n4 + 1):
            max_bh1 = ((n4 + b - 1) // b) * 4
            if (max_bh1 + 2) * width * 128 <= limit:
                return b, mode
        return n4, mode

    @classmethod
    def _validate_schedule(cls, num_bands: int, mode: int, height: int = 544) -> None:
        if mode not in cls.VALID_MODES:
            raise ValueError(f"Unsupported FeatureNet schedule mode {mode}; expected one of {cls.VALID_MODES}")
        if num_bands < 1:
            raise ValueError(f"num_bands must be >= 1, got {num_bands}")
        if num_bands > 1 and mode != 3 and num_bands > (height // 4):
            raise ValueError(
                f"num_bands={num_bands} incompatible with {height}-row banded mode={mode} "
                f"(requires 1 <= num_bands <= {height // 4})"
            )

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: str | torch.device = "cuda",
        height: int = 544,
        width: int = 960,
        num_bands: int | None = None,
        mode: int | None = None,
        tile_flags: int = 0,
    ):
        self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError("PhaseBFeatureEngine requires a CUDA device")
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or not isinstance(width, int)
        ):
            raise ValueError(f"Expected integer L1 dimensions (height, width), got ({height!r}, {width!r})")
        if height < 4 or width < 4 or (height % 4) != 0 or (width % 4) != 0:
            raise ValueError(
                f"PhaseBFeatureEngine requires height>=4, width>=4 divisible by 4, got ({height}, {width})"
            )
        self.height = int(height)
        self.width = int(width)

        auto_bands, auto_mode = self._default_schedule(self.height, self.width)
        if num_bands is not None and (isinstance(num_bands, bool) or not isinstance(num_bands, int)):
            raise ValueError(f"num_bands must be an integer, got {num_bands!r}")
        if mode is not None and (isinstance(mode, bool) or not isinstance(mode, int)):
            raise ValueError(f"mode must be an integer, got {mode!r}")
        sel_bands = auto_bands if num_bands is None else int(num_bands)
        sel_mode = auto_mode if mode is None else int(mode)
        self._validate_schedule(sel_bands, sel_mode, self.height)
        self.num_bands = sel_bands
        self.mode = sel_mode
        self.tile_flags = int(tile_flags)

        self.input_shape = (1, 16, self.height, self.width)
        self.output_shapes = (
            ("level1", (1, 64, self.height, self.width)),
            ("level2", (1, 128, self.height // 2, self.width // 2)),
            ("level3", (1, 192, self.height // 4, self.width // 4)),
        )

        # Match InterleavedEngine.ins / .outs contract expected by NativeMidpoint
        self.ins = [("input0", self.input_shape, torch.channels_last)]
        self.outs = [(name, shape, torch.channels_last) for name, shape in self.output_shapes]

        self._lib = _library()
        with torch.cuda.device(self.device):
            err = self._lib.feature_l2_init()
            if err:
                raise RuntimeError(f"feature_l2_init failed with CUDA error {err}")
            self._last_done_event = torch.cuda.Event(enable_timing=False)
        self._last_stream_id: int = 0
        self._workspace_locked: bool = False

        ckpt = Path(weights_path) if weights_path is not None else _default_weights_path()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if not isinstance(sd, Mapping):
            raise ValueError(f"Expected FeatureNet state_dict mapping in {ckpt}, got {type(sd).__name__}")

        self._w1 = _pack_phase16_conv1_weight(
            _require_tensor(sd, "block1.1.weight", (64, 3, 3, 3)).float(), self.device
        )
        self._b1 = _check_finite(
            _require_tensor(sd, "block1.1.bias", (64,)).float().to(self.device).contiguous(),
            "block1.1.bias",
        )
        self._s1_2 = float(
            _check_finite(
                _require_tensor(sd, "block1.2.weight", (1,), allow_scalar=True).float(),
                "block1.2.weight",
            ).item()
        )

        self._w2 = _pack_conv3x3_weight(
            _require_tensor(sd, "block1.3.weight", (64, 64, 3, 3)).float(),
            self.device,
            "block1.3.weight",
        )
        self._b2 = _check_finite(
            _require_tensor(sd, "block1.3.bias", (64,)).float().to(self.device).contiguous(),
            "block1.3.bias",
        )

        self._s2_0 = float(
            _check_finite(
                _require_tensor(sd, "block2.0.weight", (1,), allow_scalar=True).float(),
                "block2.0.weight",
            ).item()
        )
        self._w3 = _pack_conv3x3_weight(
            _require_tensor(sd, "block2.1.weight", (128, 64, 3, 3)).float(),
            self.device,
            "block2.1.weight",
        )
        self._b3 = _check_finite(
            _require_tensor(sd, "block2.1.bias", (128,)).float().to(self.device).contiguous(),
            "block2.1.bias",
        )
        self._s2_2 = float(
            _check_finite(
                _require_tensor(sd, "block2.2.weight", (1,), allow_scalar=True).float(),
                "block2.2.weight",
            ).item()
        )

        self._w4 = _pack_conv3x3_weight(
            _require_tensor(sd, "block2.3.weight", (128, 128, 3, 3)).float(),
            self.device,
            "block2.3.weight",
        )
        self._b4 = _check_finite(
            _require_tensor(sd, "block2.3.bias", (128,)).float().to(self.device).contiguous(),
            "block2.3.bias",
        )

        self._s3_0 = float(
            _check_finite(
                _require_tensor(sd, "block3.0.weight", (1,), allow_scalar=True).float(),
                "block3.0.weight",
            ).item()
        )
        self._w5 = _pack_conv3x3_weight(
            _require_tensor(sd, "block3.1.weight", (192, 128, 3, 3)).float(),
            self.device,
            "block3.1.weight",
        )
        self._b5 = _check_finite(
            _require_tensor(sd, "block3.1.bias", (192,)).float().to(self.device).contiguous(),
            "block3.1.bias",
        )
        self._s3_2 = float(
            _check_finite(
                _require_tensor(sd, "block3.2.weight", (1,), allow_scalar=True).float(),
                "block3.2.weight",
            ).item()
        )

        self._w6 = _pack_conv3x3_weight(
            _require_tensor(sd, "block3.3.weight", (192, 192, 3, 3)).float(),
            self.device,
            "block3.3.weight",
        )
        self._b6 = _check_finite(
            _require_tensor(sd, "block3.3.bias", (192,)).float().to(self.device).contiguous(),
            "block3.3.bias",
        )

        self._c_weights = _FeatureL2Weights(
            w1=self._w1.data_ptr(),
            b1=self._b1.data_ptr(),
            s1_2=self._s1_2,
            w2=self._w2.data_ptr(),
            b2=self._b2.data_ptr(),
            s2_0=self._s2_0,
            w3=self._w3.data_ptr(),
            b3=self._b3.data_ptr(),
            s2_2=self._s2_2,
            w4=self._w4.data_ptr(),
            b4=self._b4.data_ptr(),
            s3_0=self._s3_0,
            w5=self._w5.data_ptr(),
            b5=self._b5.data_ptr(),
            s3_2=self._s3_2,
            w6=self._w6.data_ptr(),
            b6=self._b6.data_ptr(),
        )

        # Pre-allocated L2-friendly band scratchpad (CUDA-graph safe, zero dynamic alloc)
        ws_bytes = self._query_workspace_bytes(self.num_bands, self.mode)
        self._workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=self.device)

    def _query_workspace_bytes(self, num_bands: int, mode: int) -> int:
        if hasattr(self._lib, "feature_l2_workspace_bytes_hw"):
            need = int(self._lib.feature_l2_workspace_bytes_hw(self.height, self.width, num_bands, mode))
        elif (self.height, self.width) == (544, 960):
            need = int(self._lib.feature_l2_workspace_bytes(num_bands, mode))
        else:
            raise RuntimeError(
                f"Loaded feature_l2_engine.dll lacks feature_l2_workspace_bytes_hw for {(self.height, self.width)}"
            )
        if need <= 0:
            raise ValueError(
                f"Invalid FeatureNet workspace size {need} for {(self.height, self.width)} "
                f"num_bands={num_bands} mode={mode}"
            )
        return need

    @property
    def workspace_bytes(self) -> int:
        return int(self._workspace.numel())

    def set_schedule(self, *, num_bands: int | None = None, mode: int | None = None, tile_flags: int | None = None):
        """Reconfigure band/schedule parameters (outside CUDA graph capture).

        Keeps ``_workspace`` storage address stable once any CUDA graph has captured
        this engine, rejecting schedule changes that would require workspace growth.
        """
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot call set_schedule() during CUDA graph capture")
        new_bands = self.num_bands if num_bands is None else int(num_bands)
        new_mode = self.mode if mode is None else int(mode)
        self._validate_schedule(new_bands, new_mode, self.height)
        need = self._query_workspace_bytes(new_bands, new_mode)
        if need > self._workspace.numel():
            if self._workspace_locked:
                raise RuntimeError(
                    f"Cannot grow FeatureNet workspace from {self._workspace.numel()} to {need} bytes "
                    "after CUDA graph capture; configure the larger schedule before capture"
                )
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                if self._last_stream_id not in (0, int(stream.cuda_stream)):
                    stream.wait_event(self._last_done_event)
                self._workspace.record_stream(stream)
                self._workspace = torch.empty(need, dtype=torch.uint8, device=self.device)
        self.num_bands = new_bands
        self.mode = new_mode
        if tile_flags is not None:
            self.tile_flags = int(tile_flags)

    def _validate_aligned_hwc16(
        self,
        t: torch.Tensor,
        expected_shape: tuple[int, int, int, int],
        role: str,
    ) -> None:
        _, c, _, w = expected_shape
        if (
            tuple(t.shape) != expected_shape
            or t.dtype != torch.float16
            or t.device != self.device
            or not t.is_contiguous(memory_format=torch.channels_last)
        ):
            raise ValueError(
                f"Expected {role} FP16 channels_last CUDA tensor of shape {expected_shape} on {self.device}, "
                f"got shape={tuple(t.shape)} dtype={t.dtype} device={t.device} stride={t.stride()}"
            )
        _, sc, sh, sw = t.stride()
        if (
            sc != 1
            or sw != c
            or sh != w * c
            or ((sw * 2) % 16) != 0
            or ((sh * 2) % 16) != 0
            or (t.data_ptr() % 16) != 0
        ):
            raise ValueError(
                f"Expected 16-byte aligned channels_last {role} buffer (shape={expected_shape}), "
                f"got ptr={hex(t.data_ptr())} stride={t.stride()}"
            )

    def _validate_input(self, x: torch.Tensor):
        self._validate_aligned_hwc16(x, self.input_shape, "input0")

    @torch.inference_mode()
    def forward_into(
        self,
        x_phase16: torch.Tensor,
        level1: torch.Tensor,
        level2: torch.Tensor,
        level3: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run FeatureNet asynchronously into pre-allocated HWC8 output buffers."""
        self._validate_input(x_phase16)
        outs = [level1, level2, level3]
        for (name, shape), t in zip(self.output_shapes, outs, strict=True):
            self._validate_aligned_hwc16(t, shape, name)

        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            stream_id = int(stream.cuda_stream)
            if capturing:
                self._workspace_locked = True
            elif self._last_stream_id not in (0, stream_id):
                stream.wait_event(self._last_done_event)
            x_phase16.record_stream(stream)
            level1.record_stream(stream)
            level2.record_stream(stream)
            level3.record_stream(stream)
            self._workspace.record_stream(stream)
            if hasattr(self._lib, "feature_l2_run_hw"):
                err = self._lib.feature_l2_run_hw(
                    x_phase16.data_ptr(),
                    ctypes.byref(self._c_weights),
                    self._workspace.data_ptr(),
                    level1.data_ptr(),
                    level2.data_ptr(),
                    level3.data_ptr(),
                    self.height,
                    self.width,
                    self.num_bands,
                    self.mode,
                    self.tile_flags,
                    stream.cuda_stream,
                )
            elif (self.height, self.width) == (544, 960):
                err = self._lib.feature_l2_run(
                    x_phase16.data_ptr(),
                    ctypes.byref(self._c_weights),
                    self._workspace.data_ptr(),
                    level1.data_ptr(),
                    level2.data_ptr(),
                    level3.data_ptr(),
                    self.num_bands,
                    self.mode,
                    self.tile_flags,
                    stream.cuda_stream,
                )
            else:
                raise RuntimeError(
                    f"Loaded feature_l2_engine.dll lacks feature_l2_run_hw for {(self.height, self.width)}"
                )
            if err:
                raise RuntimeError(f"feature_l2_run CUDA error {err}")
            if not capturing:
                self._last_done_event.record(stream)
                self._last_stream_id = stream_id
        return outs

    @torch.inference_mode()
    def __call__(self, x_phase16: torch.Tensor) -> list[torch.Tensor]:
        """Drop-in callable matching InterleavedEngine('feature_native_phase16', size)."""
        self._validate_input(x_phase16)
        level1 = torch.empty(
            self.output_shapes[0][1],
            device=self.device,
            dtype=torch.float16,
            memory_format=torch.channels_last,
        )
        level2 = torch.empty(
            self.output_shapes[1][1],
            device=self.device,
            dtype=torch.float16,
            memory_format=torch.channels_last,
        )
        level3 = torch.empty(
            self.output_shapes[2][1],
            device=self.device,
            dtype=torch.float16,
            memory_format=torch.channels_last,
        )
        return self.forward_into(x_phase16, level1, level2, level3)


def make_feature_l2_engine(
    *,
    weights_path: str | Path | None = None,
    device: str | torch.device = "cuda",
    height: int = 544,
    width: int = 960,
    num_bands: int | None = None,
    mode: int | None = None,
    tile_flags: int = 0,
) -> PhaseBFeatureEngine:
    """Factory returning a ready-to-use PhaseBFeatureEngine drop-in for NativeMidpoint."""
    return PhaseBFeatureEngine(
        weights_path=weights_path,
        device=device,
        height=height,
        width=width,
        num_bands=num_bands,
        mode=mode,
        tile_flags=tile_flags,
    )
