"""Player entry points sharing the Zero-TRT multi-factor dynamic-resolution native YUV adapter.

Supports:
- 100% backward-compatible `desktop_clip(source, profile="native-kernel")` (2x default).
- Dynamic any-resolution SM89 CUDA Graphs for ANY even `(W, H) >= (128, 128)` (480p, 720p,
  1080p, 1440p, 4K, portrait, ultrawide — zero CPU pad/crop, zero RGB round-trip on
  compatible YUV420P8/P10, exact `ceil64` Stock GMFSS geometry).
- Multi-factor `2x / 3x (72fps) / 4x (96fps)` and rational (`factor_num/factor_den`,
  `fps_num/fps_den`, e.g. 23.976 -> 60fps) interpolation.
- Safety fallback via `PyTorchGMFSSBase` + compiled CUDA `projection.dll` on non-SM89 GPUs,
  missing DLLs, or odd/sub-128 dimensions (zero CuPy `compile_with_cache`, zero TRT,
  zero Triton, `weights_only=True`).
- Hardened YUV fallback: pre-RGB bit-exact pass-through on `t==0` & cut-held
  frames, per-`(matrix, range, chromaloc)` `FrameEval`, exact multi-factor SC flags,
  and exact `std.AssumeFPS` updating `_DurationNum/_DurationDen`.
"""

from __future__ import annotations

import gc
from fractions import Fraction
from threading import Lock
from typing import Optional

import torch
import vapoursynth as vs

from . import interpolate
from .yuv import (
    _apply_assume_fps,
    _apply_sc_props_cow,
    _hold_singleton_clip,
    _is_cut_pair,
    _make_cuts_clip,
    _resolve_rate,
    _sc_flags_for_output,
    _stretch_clip,
    _validate_profile_rate,
    interpolate_yuv,
)


def _rgb_fallback_clip(
    source: vs.VideoNode,
    *,
    profile: str,
    kernel: str,
    factor_num: int,
    factor_den: int,
    fps_num: Optional[int],
    fps_den: Optional[int],
    sc: bool,
    sc_threshold: Optional[float],
) -> vs.VideoNode:
    factor_num, factor_den, out_fps, num_out = _resolve_rate(
        source, factor_num, factor_den, fps_num, fps_den
    )
    _validate_profile_rate(profile, factor_num, factor_den)
    if len(source) == 1:
        return _hold_singleton_clip(source, num_out, out_fps, sc=sc)

    def _resize_fn(node: vs.VideoNode):
        return node.resize.Lanczos if kernel == "lanczos" else node.resize.Bicubic

    def _run_rgb_interp(
        rgb: vs.VideoNode, *, do_sc: bool, thresh: Optional[float]
    ) -> vs.VideoNode:
        # Dynamic SM89 `native-kernel` handles ANY even resolution >= 128x128 directly
        # without CPU AddBorders/Crop; odd/sub-128 or non-SM89 clips fall back cleanly
        # to Zero-CuPy PyTorchGMFSSBase + projection.dll. Preserve legacy 1080p padding
        # only for non-`native-kernel` legacy profiles (`fast`, `playback`, `native`).
        if (
            profile != "native-kernel"
            and rgb.width <= 1920
            and rgb.height <= 1080
            and (rgb.width, rgb.height) != (1920, 1080)
        ):
            dx, dy = 1920 - rgb.width, 1080 - rgb.height
            borders = dict(
                left=dx // 2,
                right=dx - dx // 2,
                top=dy // 2,
                bottom=dy - dy // 2,
            )
            canvas = rgb.std.AddBorders(**borders)
            out = interpolate(
                canvas,
                profile=profile,
                sc=do_sc,
                sc_threshold=thresh,
                factor_num=factor_num,
                factor_den=factor_den,
            )
            return out.std.Crop(**borders)
        return interpolate(
            rgb,
            profile=profile,
            sc=do_sc,
            sc_threshold=thresh,
            factor_num=factor_num,
            factor_den=factor_den,
        )

    is_yuv = source.format is not None and source.format.color_family == vs.YUV
    if not is_yuv:
        if source.format is not None and source.format.id in (vs.RGBH, vs.RGBS):
            rgb = source
            need_back = False
        else:
            rgb = _resize_fn(source)(format=vs.RGBS)
            need_back = True
        out = _run_rgb_interp(rgb, do_sc=sc, thresh=sc_threshold)
        if need_back:
            out = _resize_fn(out)(format=source.format.id)
        return _apply_assume_fps(out, out_fps)

    # YUV fallback: preserve exact color encoding per (matrix, range, chromaloc)
    # on synthesized frames AND select original (t==0) & cut-held frames BEFORE any RGB round-trip.
    has_sub = source.format.subsampling_w > 0 or source.format.subsampling_h > 0
    cuts = _make_cuts_clip(source, sc=sc, threshold=sc_threshold)

    def _yuv_color_key(f: vs.VideoFrame) -> tuple[int, str, Optional[int]]:
        p = f.props
        mat = int(p.get("_Matrix", 1))
        if mat in (0, 2):
            mat = 1
        rng = "full" if int(p.get("_ColorRange", 1)) == 0 else "limited"
        cloc = int(p.get("_ChromaLocation", 0)) if has_sub else None
        return mat, rng, cloc

    rgb_cache: dict[tuple[int, str, Optional[int]], vs.VideoNode] = {}
    rgb_lock = Lock()

    def _choose_to_rgb(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        key = _yuv_color_key(f)
        node = rgb_cache.get(key)
        if node is None:
            mat, rng, cloc = key
            kw = {"matrix_in": mat, "range_in_s": rng}
            if cloc is not None:
                kw["chromaloc_in"] = cloc
            built = _resize_fn(source)(format=vs.RGBS, **kw)
            with rgb_lock:
                node = rgb_cache.setdefault(key, built)
        return node

    rgb_tmpl = source.std.BlankClip(format=vs.RGBS)
    rgb = rgb_tmpl.std.FrameEval(_choose_to_rgb, prop_src=source)
    synth_rgb = _apply_assume_fps(
        _run_rgb_interp(rgb, do_sc=False, thresh=None), out_fps
    )

    src_stretched = _stretch_clip(source, num_out, factor_num, factor_den, out_fps)
    cuts_stretched = (
        _stretch_clip(cuts, num_out, factor_num, factor_den, out_fps)
        if cuts is not None
        else None
    )
    cuts_right_stretched = (
        _stretch_clip(cuts[1:] + cuts[-1], num_out, factor_num, factor_den, out_fps)
        if cuts is not None
        else None
    )

    yuv_cache: dict[tuple[int, str, Optional[int]], vs.VideoNode] = {}
    yuv_lock = Lock()

    def _choose_to_yuv(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        key = _yuv_color_key(f)
        node = yuv_cache.get(key)
        if node is None:
            mat, rng, cloc = key
            kw = {"matrix": mat, "range_s": rng}
            if cloc is not None:
                kw["chromaloc"] = cloc
            built = _resize_fn(synth_rgb)(format=source.format.id, **kw)
            with yuv_lock:
                node = yuv_cache.setdefault(key, built)
        return node

    synth_yuv = src_stretched.std.FrameEval(_choose_to_yuv, prop_src=src_stretched)
    prop_srcs = (
        [src_stretched, cuts_stretched, cuts_right_stretched]
        if cuts_stretched is not None
        else [src_stretched]
    )
    num_src = len(source)

    def _select_fb(n: int, f) -> vs.VideoNode:
        k = n * factor_den
        real_n = k // factor_num
        rem = k % factor_num
        cut_f = f[1] if cuts_stretched is not None else None
        cut_b = f[2] if (cuts_right_stretched is not None and real_n < num_src - 1) else None
        is_cut = _is_cut_pair(real_n, num_src, cut_f, cut_b)
        if rem == 0 or is_cut:
            return src_stretched
        return synth_yuv

    selected = src_stretched.std.FrameEval(_select_fb, prop_src=prop_srcs)

    if cuts_stretched is not None:
        def _fix_fb_sc(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
            k = n * factor_den
            real_n = k // factor_num
            prev_real_n = ((n - 1) * factor_den) // factor_num if n > 0 else -1
            next_real_n = ((n + 1) * factor_den) // factor_num if n + 1 < num_out else num_src
            cut_b = f[2] if real_n < num_src - 1 else None
            sc_p, sc_n = _sc_flags_for_output(
                f[1],
                f[0],
                is_first_of_src=(n == 0) or (prev_real_n < real_n),
                is_last_of_src=(n + 1 >= num_out) or (next_real_n > real_n),
                cut_next_f=cut_b,
            )
            return _apply_sc_props_cow(f[0], sc_p, sc_n)

        selected = selected.std.ModifyFrame(
            [selected, cuts_stretched, cuts_right_stretched], _fix_fb_sc
        )

    return _apply_assume_fps(selected, out_fps)


def desktop_clip(
    source: vs.VideoNode,
    profile: str = "playback",
    *,
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: Optional[int] = None,
    fps_den: Optional[int] = None,
    sc: bool = True,
    sc_threshold: Optional[float] = 0.2,
) -> vs.VideoNode:
    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()

    def rgb_path() -> vs.VideoNode:
        return _rgb_fallback_clip(
            source,
            profile=profile,
            kernel="lanczos",
            factor_num=factor_num,
            factor_den=factor_den,
            fps_num=fps_num,
            fps_den=fps_den,
            sc=sc,
            sc_threshold=sc_threshold,
        )

    out = interpolate_yuv(
        source,
        rgb_path,
        threshold=sc_threshold,
        kernel="lanczos",
        profile=profile,
        factor_num=factor_num,
        factor_den=factor_den,
        fps_num=fps_num,
        fps_den=fps_den,
        sc=sc,
    )
    factor = out.fps / source.fps if source.fps else Fraction(factor_num, factor_den)
    if factor.denominator == 1:
        # The DirectShow bridge sums output durations to build its presentation clock.
        # Split each actual source interval, including gaps after a seek or a dropped frame.
        timing = vs.core.std.Interleave([source] * factor.numerator)
        out = out.std.CopyFrameProps(timing, props=["_DurationNum", "_DurationDen"])
    return out


def mpv_clip(
    source: vs.VideoNode,
    profile: str = "playback",
    *,
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: Optional[int] = None,
    fps_den: Optional[int] = None,
    sc: bool = True,
    sc_threshold: Optional[float] = 0.2,
) -> vs.VideoNode:
    def rgb_path() -> vs.VideoNode:
        return _rgb_fallback_clip(
            source,
            profile=profile,
            kernel="bicubic",
            factor_num=factor_num,
            factor_den=factor_den,
            fps_num=fps_num,
            fps_den=fps_den,
            sc=sc,
            sc_threshold=sc_threshold,
        )

    return interpolate_yuv(
        source,
        rgb_path,
        threshold=sc_threshold,
        kernel="bicubic",
        profile=profile,
        factor_num=factor_num,
        factor_den=factor_den,
        fps_num=fps_num,
        fps_den=fps_den,
        sc=sc,
    )
