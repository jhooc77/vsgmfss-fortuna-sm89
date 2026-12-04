"""Real-time multi-factor interpolation using GMFSS Fortuna Base (Zero-TRT on SM89)."""

from __future__ import annotations

from threading import Lock
from typing import Optional

import numpy as np
import torch
import vapoursynth as vs

from .yuv import (
    _apply_assume_fps,
    _apply_sc_props_cow,
    _hold_singleton_clip,
    _is_cut_pair,
    _remap_rational,
    _resolve_rate,
    _sc_flags_for_output,
    _stretch_clip,
    _tag_t0_sc_clip,
    _validate_profile_rate,
    supports_native_sm89_resolution,
)


def _make_rgb_cuts(
    clip: vs.VideoNode,
    *,
    sc: bool,
    sc_threshold: Optional[float],
) -> Optional[vs.VideoNode]:
    if not sc:
        return None
    if sc_threshold is None:
        return clip
    return clip.resize.Bicubic(format=vs.GRAY8, matrix_s="709").misc.SCDetect(
        sc_threshold
    )


def interpolate(
    clip: vs.VideoNode,
    *,
    device_index: int = 0,
    sc_threshold: Optional[float] = None,
    profile: str = "fast",
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: Optional[int] = None,
    fps_den: Optional[int] = None,
    sc: bool = True,
) -> vs.VideoNode:
    """Interpolate planar RGBH or RGBS frames with GMFSS Base at integer or rational rates.

    - On SM89 with `profile="native-kernel"`, ANY even resolution `>= 128x128` (480p,
      720p, 1080p, 1440p, 4K, portrait, ultrawide) runs natively on Zero-TRT SM89
      `NativeMidpoint(height=H, width=W)` using exact `ceil64` Stock GMFSS geometry.
    - 1920x1080 clips also support legacy profiles (`native`, `playback`, `fast`).
    - Non-SM89 GPUs, missing Phase C DLLs, odd/sub-128 dims, or legacy non-1080p clips
      use `PyTorchGMFSSBase` backed by compiled CUDA `projection.dll` (zero CuPy
      `compile_with_cache`, zero TRT, zero Triton, `weights_only=True`).
    - Reuses `run_shared()` (Motion + MetricNet) across all intermediate timesteps `t`
      of the same source pair, updates `_DurationNum/_DurationDen` via `std.AssumeFPS`,
      and tags exact multi-factor `_SceneChangePrev`/`_SceneChangeNext`.
    """
    if clip.format is None or clip.format.id not in (vs.RGBH, vs.RGBS):
        raise vs.Error("GMFSS realtime expects a constant-format RGBH or RGBS clip")
    if not clip.num_frames:
        raise vs.Error("GMFSS realtime needs a nonempty clip")

    factor_num, factor_den, out_fps, num_out = _resolve_rate(
        clip, factor_num, factor_den, fps_num, fps_den
    )
    _validate_profile_rate(profile, factor_num, factor_den)
    if clip.num_frames == 1:
        return _hold_singleton_clip(clip, num_out, out_fps, sc=sc)

    cuts = _make_rgb_cuts(clip, sc=sc, sc_threshold=sc_threshold)
    cuts_right = cuts[1:] + cuts[-1] if cuts is not None else None
    right = clip[1:] + clip[-1]
    device = torch.device("cuda", device_index)
    dtype = torch.float16 if clip.format.id == vs.RGBH else torch.float32
    shape = (1, 3, clip.height, clip.width)
    is_1080p = (clip.width, clip.height) == (1920, 1080)
    use_dynamic_sm89 = False

    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            if is_1080p and profile == "fast":
                from .model import Midpoint

                model = Midpoint()
            elif profile == "native-kernel":
                from .faithful import (
                    PyTorchGMFSSBase,
                    make_learned_model,
                    phaseC_zero_trt_ready,
                )

                if supports_native_sm89_resolution(
                    clip.width, clip.height
                ) and phaseC_zero_trt_ready(device):
                    model = make_learned_model(
                        profile, height=clip.height, width=clip.width
                    )
                    use_dynamic_sm89 = True
                else:
                    model = PyTorchGMFSSBase(clip.height, clip.width, device=device)
            elif not is_1080p:
                from .faithful import PyTorchGMFSSBase

                model = PyTorchGMFSSBase(clip.height, clip.width, device=device)
            else:
                from .faithful import make_learned_model

                model = make_learned_model(profile, height=1080, width=1920)

    use_fp32_prep = (
        dtype == torch.float32
        and profile != "fast"
        and (use_dynamic_sm89 or (is_1080p and profile != "native-kernel"))
    )
    prep_dtype = torch.float32 if use_fp32_prep else torch.float16
    staging = [torch.empty(shape, dtype=dtype, pin_memory=True) for _ in range(2)]
    result = torch.empty(shape, dtype=dtype, pin_memory=True)
    lock = Lock()
    finished = torch.cuda.Event(blocking=True)

    # Endpoint + shared(Motion+MetricNet) cache across multi-factor timesteps of one pair.
    slot_idx = [-1, -1]
    slot_ep: list = [None, None]
    shared_pair_idx = -1
    shared_state = None
    shared_slots = (0, 1)

    def _upload_prepare(frame: vs.VideoFrame, slot: int):
        planes = staging[slot][0].numpy()
        for c in range(3):
            np.copyto(planes[c], np.asarray(frame[c]))
        gpu = staging[slot].to(device=device, dtype=prep_dtype, non_blocking=True)
        return model.prepare(gpu.clamp_(0.0, 1.0))

    def _resolve_endpoints(s0: int, s1: int, f0: vs.VideoFrame, f1: vs.VideoFrame):
        if slot_idx[0] == s0 and slot_idx[1] == s1:
            return 0, 1
        if slot_idx[1] == s0 and slot_idx[0] == s1:
            return 1, 0
        if slot_idx[0] == s0:
            a = 0
        elif slot_idx[1] == s0:
            a = 1
        elif slot_idx[0] == s1:
            a = 1
        elif slot_idx[1] == s1:
            a = 0
        else:
            a = 0
        b = 1 - a
        if slot_idx[a] != s0:
            slot_ep[a] = _upload_prepare(f0, a)
            slot_idx[a] = s0
        if slot_idx[b] != s1:
            slot_ep[b] = _upload_prepare(f1, b)
            slot_idx[b] = s1
        return a, b

    def _run_pair_at_t(
        pair_n: int,
        f0: vs.VideoFrame,
        f1: vs.VideoFrame,
        t_val: float,
        sc_p: Optional[int],
        sc_n: Optional[int],
    ) -> vs.VideoFrame:
        nonlocal shared_pair_idx, shared_state, shared_slots
        with lock, torch.cuda.device(device), torch.cuda.stream(stream):
            try:
                a_slot, b_slot = _resolve_endpoints(pair_n, pair_n + 1, f0, f1)
                a_ep, b_ep = slot_ep[a_slot], slot_ep[b_slot]
                if hasattr(model, "run_shared") and hasattr(model, "synthesize_at"):
                    if shared_pair_idx != pair_n or shared_slots != (a_slot, b_slot):
                        shared_state = model.run_shared(a_ep, b_ep)
                        shared_pair_idx = pair_n
                        shared_slots = (a_slot, b_slot)
                    output = model.synthesize_at(a_ep, b_ep, shared_state, t=t_val)
                else:
                    if t_val != 0.5:
                        raise ValueError(
                            f"GMFSS profile={profile!r} model does not support non-midpoint timestep t={t_val}"
                        )
                    output = model(a_ep, b_ep)
                result.copy_(output.to(dtype=dtype), non_blocking=True)
                finished.record(stream)
                finished.synchronize()
                frame = f0.copy()
                for c, plane in enumerate(result[0].numpy()):
                    np.copyto(np.asarray(frame[c]), plane)
                if sc_p is not None:
                    frame.props["_SceneChangePrev"] = int(sc_p)
                if sc_n is not None:
                    frame.props["_SceneChangeNext"] = int(sc_n)
                return frame
            except Exception:
                slot_idx[0] = slot_idx[1] = -1
                slot_ep[0] = slot_ep[1] = None
                shared_pair_idx = -1
                shared_state = None
                stream.synchronize()
                raise

    num_src = clip.num_frames

    if factor_den == 1:
        deps = [clip, right] + ([cuts, cuts_right] if cuts is not None else [])

        def _make_mid(step_k: int) -> vs.VideoNode:
            t_val = step_k / factor_num
            is_last_step = step_k == factor_num - 1

            @torch.inference_mode()
            def _eval(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
                cut_f = f[2] if cuts is not None else None
                cut_b = f[3] if (cuts_right is not None and n < num_src - 1) else None
                sc_p, sc_n = _sc_flags_for_output(
                    cut_f, f[0], is_first_of_src=False, is_last_of_src=is_last_step, cut_next_f=cut_b
                )
                if _is_cut_pair(n, num_src, cut_f, cut_b):
                    return _apply_sc_props_cow(f[0], sc_p, sc_n)
                return _run_pair_at_t(n, f[0], f[1], t_val, sc_p, sc_n)

            return clip.std.ModifyFrame(clips=deps, selector=_eval)

        t0_node = _tag_t0_sc_clip(clip, cuts, cuts_right) if cuts is not None else clip
        out = vs.core.std.Interleave(
            [t0_node] + [_make_mid(k) for k in range(1, factor_num)]
        )
        return _apply_assume_fps(out, out_fps)

    # Rational factor (factor_den > 1)
    clip0 = _stretch_clip(clip, num_out, factor_num, factor_den, out_fps)
    clip1 = _stretch_clip(right, num_out, factor_num, factor_den, out_fps)
    deps = [clip0, clip1]
    if cuts is not None:
        deps.append(_stretch_clip(cuts, num_out, factor_num, factor_den, out_fps))
        deps.append(_stretch_clip(cuts_right, num_out, factor_num, factor_den, out_fps))

    @torch.inference_mode()
    def _eval_rational(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        k = n * factor_den
        real_n = k // factor_num
        rem = k % factor_num
        prev_real_n = ((n - 1) * factor_den) // factor_num if n > 0 else -1
        next_real_n = ((n + 1) * factor_den) // factor_num if n + 1 < num_out else num_src
        is_first = (n == 0) or (prev_real_n < real_n)
        is_last = (n + 1 >= num_out) or (next_real_n > real_n)
        cut_f = f[2] if cuts is not None else None
        cut_b = f[3] if (cuts_right is not None and real_n < num_src - 1) else None
        sc_p, sc_n = _sc_flags_for_output(
            cut_f, f[0], is_first_of_src=is_first, is_last_of_src=is_last, cut_next_f=cut_b
        )
        if rem == 0 or _is_cut_pair(real_n, num_src, cut_f, cut_b):
            return _apply_sc_props_cow(f[0], sc_p, sc_n)
        return _run_pair_at_t(real_n, f[0], f[1], rem / factor_num, sc_p, sc_n)

    out = clip0.std.ModifyFrame(clips=deps, selector=_eval_rational)
    return _apply_assume_fps(out, out_fps)
