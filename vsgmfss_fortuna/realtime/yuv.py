"""Multi-factor playback adapter for VapourSynth clips with 4:2:0 chroma.

Supports 2x, 3x (72fps), 4x (96fps), and arbitrary rational frame rates
(`factor_num/factor_den` or `fps_num/fps_den`, e.g. 23.976 -> 60fps) on ANY even
resolution >= 128x128 YUV420P8 / YUV420P10 natively on SM89 (zero CPU pad/crop,
zero RGB round-trip, exact `ceil64` Stock GMFSS geometry) with:
- Exact `std.AssumeFPS` updating `_DurationNum/_DurationDen` on all frames.
- Exact multi-factor `_SceneChangePrev` (first frame after cut) and
  `_SceneChangeNext` (last frame before cut) CoW tagging.
- Overlapped per-frame AVX2 unpack + lookahead H2D upload via `PinnedPair`.
- Zero top-level TensorRT/Triton/CuPy imports.
"""

from __future__ import annotations

from fractions import Fraction
import math
from functools import partial
from threading import Lock
from typing import Callable, Optional

import numpy as np
import torch
import vapoursynth as vs

from .color import to_rgb, to_yuv


def supports_native_sm89_resolution(width: int, height: int) -> bool:
    """Return True iff `(width, height)` is supported by dynamic SM89 CUDA synthesis."""
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
    ):
        return False
    return width >= 128 and height >= 128 and (width % 2) == 0 and (height % 2) == 0


def _compatible(frame: vs.VideoFrame) -> bool:
    p = frame.props
    return (
        p.get("_Matrix", 1) in (1, 2)
        and p.get("_FieldBased", 0) == 0
        and p.get("_ColorRange", 1) == 1
        and p.get("_ChromaLocation", 0) == 0
    )


def _resolve_rate(
    source: vs.VideoNode,
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: Optional[int] = None,
    fps_den: Optional[int] = None,
) -> tuple[int, int, Optional[Fraction], int]:
    """Validate and normalize target interpolation rate to reduced `(num, den, out_fps, num_out)`."""
    if factor_num < 1 or factor_den < 1:
        raise vs.Error("GMFSS: factor_num and factor_den must be at least 1")
    if (fps_num is None) != (fps_den is None):
        raise vs.Error("GMFSS: fps_num and fps_den must both be specified or both omitted")
    if fps_num is not None and fps_den is not None:
        if fps_num < 1 or fps_den < 1:
            raise vs.Error("GMFSS: fps_num and fps_den must be at least 1")
        if source.fps == 0:
            raise vs.Error("GMFSS: clip has no valid frame rate for fps_num/fps_den")
        factor = Fraction(fps_num, fps_den) / source.fps
        factor_num, factor_den = factor.as_integer_ratio()
    g = math.gcd(int(factor_num), int(factor_den))
    factor_num = int(factor_num) // g
    factor_den = int(factor_den) // g
    if factor_num <= factor_den:
        raise vs.Error("GMFSS: target frame rate must be higher than source frame rate")
    if factor_den > 1 and source.fps == 0:
        raise vs.Error("GMFSS: clip has no valid frame rate for rational interpolation (factor_den > 1)")
    out_fps = source.fps * Fraction(factor_num, factor_den) if source.fps != 0 else None
    num_out = (len(source) * factor_num + factor_den - 1) // factor_den
    return factor_num, factor_den, out_fps, num_out


def _validate_profile_rate(profile: str, factor_num: int, factor_den: int) -> None:
    if profile == "fast" and (factor_num, factor_den) != (2, 1):
        raise ValueError(
            f"GMFSS profile='fast' only supports 2x midpoint (factor_num=2, factor_den=1), "
            f"got {factor_num}/{factor_den}; use profile='native-kernel' or 'playback' for multi-factor/rational rates"
        )


def _is_cut_pair(
    n: int,
    num_src: int,
    cut_a: Optional[vs.VideoFrame],
    cut_b: Optional[vs.VideoFrame] = None,
) -> bool:
    """Return True if pair `(n, n+1)` is at end-of-clip or crosses a scene cut on A or B."""
    if n >= num_src - 1:
        return True
    if cut_a is not None and bool(cut_a.props.get("_SceneChangeNext")):
        return True
    if cut_b is not None and bool(cut_b.props.get("_SceneChangePrev")):
        return True
    return False


def _apply_assume_fps(
    clip: vs.VideoNode, out_fps: Optional[Fraction]
) -> vs.VideoNode:
    if out_fps is None:
        return clip
    return clip.std.AssumeFPS(fpsnum=out_fps.numerator, fpsden=out_fps.denominator)


def _sc_flags_for_output(
    cut_f: Optional[vs.VideoFrame],
    src_f: Optional[vs.VideoFrame] = None,
    *,
    is_first_of_src: bool,
    is_last_of_src: bool,
    cut_next_f: Optional[vs.VideoFrame] = None,
) -> tuple[Optional[int], Optional[int]]:
    """Compute exact (_SceneChangePrev, _SceneChangeNext) for one output frame.

    Invariant:
      - `_SceneChangeNext=1` ONLY on the last output frame before a cut (including cuts
        signaled only via `_SceneChangePrev=1` on the adjacent next source frame B).
      - `_SceneChangePrev=1` ONLY on the first output frame after a cut.
      - Never duplicated onto subsequent generated or held frames.
    """
    if cut_f is None:
        return None, None
    cp = cut_f.props
    sp = src_f.props if src_f is not None else {}
    np_ = cut_next_f.props if cut_next_f is not None else {}
    sc_prev: Optional[int] = None
    sc_next: Optional[int] = None
    if "_SceneChangePrev" in cp or "_SceneChangePrev" in sp:
        val = bool(cp.get("_SceneChangePrev", sp.get("_SceneChangePrev", 0)))
        sc_prev = 1 if (is_first_of_src and val) else 0
    next_from_b = bool(np_.get("_SceneChangePrev", 0))
    if "_SceneChangeNext" in cp or "_SceneChangeNext" in sp or next_from_b:
        val = bool(cp.get("_SceneChangeNext", sp.get("_SceneChangeNext", 0))) or next_from_b
        sc_next = 1 if (is_last_of_src and val) else 0
    return sc_prev, sc_next


def _apply_sc_props_cow(
    frame: vs.VideoFrame,
    sc_prev: Optional[int],
    sc_next: Optional[int],
) -> vs.VideoFrame:
    """Update `_SceneChangePrev`/`_SceneChangeNext` via CoW `frame.copy()` ONLY if changed."""
    p = frame.props
    need_prev = (
        sc_prev is not None
        and (("_SceneChangePrev" not in p) or int(p["_SceneChangePrev"]) != sc_prev)
    )
    need_next = (
        sc_next is not None
        and (("_SceneChangeNext" not in p) or int(p["_SceneChangeNext"]) != sc_next)
    )
    if not need_prev and not need_next:
        return frame
    out = frame.copy()
    if sc_prev is not None:
        out.props["_SceneChangePrev"] = int(sc_prev)
    if sc_next is not None:
        out.props["_SceneChangeNext"] = int(sc_next)
    return out


def _make_cuts_clip(
    source: vs.VideoNode,
    *,
    sc: bool,
    threshold: Optional[float],
) -> Optional[vs.VideoNode]:
    if not sc:
        return None
    if threshold is None:
        return source
    # Plane zero already carries BT.709 luma, independent of chroma resampling.
    return source.resize.Point(format=vs.GRAY8).misc.SCDetect(threshold)


def _hold_singleton_clip(
    source: vs.VideoNode,
    num_out: int,
    out_fps: Optional[Fraction],
    *,
    sc: bool,
) -> vs.VideoNode:
    """Hold a 1-frame clip to `num_out` frames with exact boundary SC flags and FPS."""
    held = _apply_assume_fps(vs.core.std.Interleave([source] * num_out), out_fps)
    if not sc or num_out <= 1:
        return held

    def _tag_singleton(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        sc_p, sc_n = _sc_flags_for_output(
            f, f, is_first_of_src=(n == 0), is_last_of_src=(n == num_out - 1)
        )
        return _apply_sc_props_cow(f, sc_p, sc_n)

    return held.std.ModifyFrame(held, _tag_singleton)


def _tag_t0_sc_clip(
    source: vs.VideoNode,
    cuts: Optional[vs.VideoNode],
    cuts_right: Optional[vs.VideoNode] = None,
) -> vs.VideoNode:
    """Tag t==0 frames in integer-factor Interleave with exact boundary SC flags."""
    if cuts is None:
        return source
    num_src = len(source)
    if cuts_right is None:
        cuts_right = cuts[1:] + cuts[-1]

    def _tag_t0(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        cut_b = f[2] if n < num_src - 1 else None
        sc_p, sc_n = _sc_flags_for_output(
            f[1], f[0], is_first_of_src=True, is_last_of_src=False, cut_next_f=cut_b
        )
        return _apply_sc_props_cow(f[0], sc_p, sc_n)

    return source.std.ModifyFrame([source, cuts, cuts_right], _tag_t0)


def _remap_rational(
    clip: vs.VideoNode,
    num_out: int,
    factor_num: int,
    factor_den: int,
    out_fps: Optional[Fraction],
) -> vs.VideoNode:
    """Index-map `clip` to rational output rate without building a huge Interleave graph."""
    tmpl = clip.std.BlankClip(
        length=num_out,
        fpsnum=out_fps.numerator if out_fps is not None else 0,
        fpsden=out_fps.denominator if out_fps is not None else 1,
    )
    last = len(clip) - 1

    def _pick(n: int) -> vs.VideoNode:
        return clip[min((n * factor_den) // factor_num, last)]

    res = tmpl.std.FrameEval(_pick)
    return _apply_assume_fps(res, out_fps)


def _stretch_clip(
    node: vs.VideoNode,
    num_out: int,
    factor_num: int,
    factor_den: int,
    out_fps: Optional[Fraction],
) -> vs.VideoNode:
    if factor_num <= 16:
        st = vs.core.std.Interleave([node] * factor_num)[::factor_den]
        return _apply_assume_fps(st, out_fps)
    return _remap_rational(node, num_out, factor_num, factor_den, out_fps)


def _build_runtime(
    source: vs.VideoNode,
    kernel: str,
    profile: str,
    max_k: int,
):
    """Instantiate model, CUDA stream, staging buffers, and PinnedPair / graph driver."""
    h, w = source.height, source.width
    depth = source.format.bits_per_sample
    dtype = torch.uint8 if depth == 8 else torch.uint16
    device = torch.device("cuda", 0)
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device, priority=-1)
        with torch.cuda.stream(stream):
            if profile == "fast":
                from .model import Midpoint
                from .playback_graph import PlaybackGraph

                model = Midpoint()
                graph_cls = PlaybackGraph
            else:
                from .faithful import LearnedGraph, make_learned_model

                model = make_learned_model(profile, height=h, width=w)
                graph_cls = LearnedGraph

    input_dtype = getattr(model, "input_dtype", torch.float16)
    encode_output = partial(to_yuv, bits=depth, kernel=kernel)
    encode_pinned = None
    native = profile in ("native", "native-kernel")

    if native and torch.cuda.get_device_capability(device) == (8, 9):
        from .native_synthesis import NativeMidpoint

        if isinstance(model, NativeMidpoint):
            model.raw_grid_output = True
            if getattr(model, "uses_phaseC_gridnet", False):
                # Phase C writes YUV directly in synthesize_at(..., dest=...); defer FusedTailYUV
                # allocation to fallback-only to save 8.29 MB VRAM on steady-state runs.
                encode_output = lambda img, dest=None: model.make_yuv_encoder(depth, kernel)(
                    img, dest=dest
                )
                encode_pinned = None
            else:
                encode_output = model.make_yuv_encoder(depth, kernel)
                encode_pinned = encode_output

    decode_fn = lambda x: to_rgb(x, h, w, depth, kernel, dtype=input_dtype)
    run = graph_cls(model, decode_fn, encode_output)

    lookahead = native and len(source) > 2
    staging = [
        torch.empty(h * w * 3 // 2, dtype=dtype, pin_memory=True)
        for _ in range(3 if lookahead else 2)
    ]
    result = torch.empty_like(staging[0], pin_memory=True)
    pair = None
    copy_planes = None
    transfer_planes = None
    piped = False

    if native:
        from .pinned_pair import PinnedPair
        from .plane_copy import load_copy, transfer

        copy_planes = load_copy()
        transfer_planes = transfer if copy_planes is not None else None
        piped = profile == "native-kernel" and lookahead and copy_planes is not None
        with torch.cuda.device(device), torch.cuda.stream(stream):
            pair = PinnedPair(
                model,
                decode_fn,
                encode_output,
                staging,
                result,
                overlap_io=piped,
                encode_pinned=encode_pinned,
                max_k=max_k,
                bits=depth,
                kernel=kernel,
                stream=stream,
                copy_planes=copy_planes,
                piped=piped,
                height=h,
                width=w,
            )

    def _plane_views(buf: torch.Tensor):
        flat = buf.numpy()
        c = h * w // 4
        return (
            flat[: h * w].reshape(h, w),
            flat[h * w : h * w + c].reshape(h // 2, w // 2),
            flat[-c:].reshape(h // 2, w // 2),
        )

    staging_views = [_plane_views(b) for b in staging]
    staging_ptrs = [int(b.data_ptr()) for b in staging]

    def pack_frame(frame: vs.VideoFrame, host_slot: int) -> None:
        if copy_planes is not None:
            transfer_planes(copy_planes, staging_ptrs[host_slot], frame, False)
            return
        views = staging_views[host_slot]
        for c in range(3):
            np.copyto(views[c], np.asarray(frame[c]))

    def unpack_frame(pinned_buf: torch.Tensor, out_frame: vs.VideoFrame) -> None:
        if copy_planes is not None:
            transfer_planes(copy_planes, int(pinned_buf.data_ptr()), out_frame, True)
            return
        views = _plane_views(pinned_buf)
        for c in range(3):
            np.copyto(np.asarray(out_frame[c]), views[c])

    def make_output_frame(
        template_frame: vs.VideoFrame,
        sc_prev: Optional[int],
        sc_next: Optional[int],
    ) -> vs.VideoFrame:
        if copy_planes is not None:
            output = vs.core.create_video_frame(template_frame.format, w, h)
            try:
                output.props.update(template_frame.props)
            except (TypeError, ValueError, vs.Error):
                output = template_frame.copy()
        else:
            output = template_frame.copy()
        if sc_prev is not None:
            output.props["_SceneChangePrev"] = int(sc_prev)
        if sc_next is not None:
            output.props["_SceneChangeNext"] = int(sc_next)
        return output

    return (
        device,
        stream,
        model,
        run,
        pair,
        staging,
        result,
        piped,
        lookahead,
        pack_frame,
        unpack_frame,
        make_output_frame,
    )


def _fast_integer_mids(
    source: vs.VideoNode,
    right: vs.VideoNode,
    threshold: Optional[float],
    kernel: str,
    profile: str,
    *,
    factor_num: int,
    sc: bool,
    cuts: Optional[vs.VideoNode] = None,
) -> list[vs.VideoNode]:
    """Build `[mid_1, ..., mid_{factor_num-1}]` sharing ONE engine & PinnedPair."""
    k_mids = factor_num - 1
    (
        device,
        stream,
        model,
        run,
        pair,
        staging,
        result,
        piped,
        lookahead,
        pack_frame,
        unpack_frame,
        make_output_frame,
    ) = _build_runtime(source, kernel, profile, max_k=k_mids)

    lock = Lock()
    num_src = len(source)
    if cuts is None:
        cuts = _make_cuts_clip(source, sc=sc, threshold=threshold)
    lookahead_clip = right[1:] + right[-1] if lookahead else None
    cuts_next = cuts[1:] + cuts[-1] if cuts is not None else None
    markers = (
        source.std.BlankClip(width=16, height=16, format=vs.GRAY8)
        if piped
        else None
    )

    deps = [source, right]
    idx_cut = -1
    idx_la = -1
    idx_cut_next = -1
    if cuts is not None:
        idx_cut = len(deps)
        deps.append(cuts)
    if lookahead_clip is not None:
        idx_la = len(deps)
        deps.append(lookahead_clip)
    if cuts_next is not None:
        idx_cut_next = len(deps)
        deps.append(cuts_next)

    batch_ts = tuple(j / factor_num for j in range(1, factor_num))
    finished = torch.cuda.Event(blocking=True)
    legacy_last_idx = -1

    def _resolve_frame(n, f):
        if "Source" in f.props:
            return f.props["Source"]
        return f.props["Ready"]()

    def _make_marker_source(frame: vs.VideoFrame) -> vs.VideoFrame:
        marker = vs.core.create_video_frame(markers.format, 16, 16)
        marker.props["Source"] = frame
        return marker

    def _make_marker_future(future) -> vs.VideoFrame:
        marker = vs.core.create_video_frame(markers.format, 16, 16)
        marker.props["Ready"] = future.result
        return marker

    def _make_mid_node(step_k: int) -> vs.VideoNode:
        is_last_step = step_k == factor_num - 1
        t_val = step_k / factor_num

        @torch.inference_mode()
        def _eval_step(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
            nonlocal legacy_last_idx
            a = f[0]
            b = f[1]
            cut_f = f[idx_cut] if idx_cut >= 0 else None
            cut_b = f[idx_cut_next] if (idx_cut_next >= 0 and n < num_src - 1) else None
            sc_p, sc_n = _sc_flags_for_output(
                cut_f, a, is_first_of_src=False, is_last_of_src=is_last_step, cut_next_f=cut_b
            )
            is_cut = _is_cut_pair(n, num_src, cut_f, cut_b)
            if is_cut:
                if pair is not None and piped and is_last_step and idx_la >= 0 and n + 2 < num_src:
                    next_is_cut = (
                        idx_cut_next >= 0
                        and bool(f[idx_cut_next].props.get("_SceneChangeNext"))
                    )
                    if not next_is_cut:
                        with lock:
                            try:
                                if pair.slot_frame_idx[0] == n + 1 or pair.staged_frame_idx[0] == n + 1:
                                    target_b = 0
                                elif pair.slot_frame_idx[1] == n + 1 or pair.staged_frame_idx[1] == n + 1:
                                    target_b = 1
                                else:
                                    target_b = 0
                                pair.ensure_prepared(b, n + 1, target_b, pack_frame)
                                pair.prefetch_next(
                                    f[idx_la], n + 2, 1 - target_b, pack_frame
                                )
                            except Exception:
                                pair.stream.synchronize()
                                pair.reset_state()
                                raise
                held = _apply_sc_props_cow(a, sc_p, sc_n)
                return _make_marker_source(held) if piped else held

            if pair is not None:
                with lock:
                    try:
                        next_is_cut = (
                            idx_cut_next >= 0
                            and bool(f[idx_cut_next].props.get("_SceneChangeNext"))
                        )
                        la_frame = (
                            f[idx_la]
                            if (idx_la >= 0 and n + 2 < num_src and not next_is_cut)
                            else None
                        )
                        la_idx = n + 2 if la_frame is not None else -1
                        res = pair.submit_pair_midpoints(
                            n,
                            n,
                            n + 1,
                            a,
                            b,
                            batch_ts,
                            step_k - 1,
                            pack_frame,
                            lambda: make_output_frame(a, sc_p, sc_n),
                            unpack_frame,
                            lookahead_frame=la_frame,
                            lookahead_idx=la_idx,
                        )
                    except Exception:
                        pair.stream.synchronize()
                        pair.reset_state()
                        raise
                return _make_marker_future(res) if piped else res

            # Non-native profile (`fast` or `playback`)
            with lock, torch.cuda.device(device), torch.cuda.stream(stream):
                try:
                    reuse_left = legacy_last_idx == n and step_k == 1
                    legacy_last_idx = -1
                    first = None
                    if not reuse_left:
                        pack_frame(a, 0)
                        first = staging[0]
                    pack_frame(b, 1)
                    if hasattr(run, "__call__"):
                        if t_val != 0.5:
                            if profile == "fast":
                                raise ValueError(
                                    f"GMFSS profile='fast' does not support non-midpoint timestep t={t_val}"
                                )
                            out_gpu = run(first, staging[1], t=t_val)
                        else:
                            out_gpu = run(first, staging[1])
                    else:
                        raise RuntimeError("Invalid runtime graph")
                    result.copy_(out_gpu, non_blocking=True)
                    finished.record(stream)
                    finished.synchronize()
                    output = make_output_frame(a, sc_p, sc_n)
                    unpack_frame(result, output)
                    if is_last_step:
                        legacy_last_idx = n + 1
                    return output
                except Exception:
                    legacy_last_idx = -1
                    stream.synchronize()
                    if hasattr(run, "reset_state"):
                        run.reset_state()
                    raise

        if piped:
            tokens = markers.std.ModifyFrame(deps, _eval_step)
            tokens.std.SetVideoCache(mode=0)
            return source.std.ModifyFrame(tokens, _resolve_frame)
        return source.std.ModifyFrame(deps, _eval_step)

    return [_make_mid_node(k) for k in range(1, factor_num)]


def _fast_rational_clip(
    source: vs.VideoNode,
    right: vs.VideoNode,
    threshold: Optional[float],
    kernel: str,
    profile: str,
    *,
    factor_num: int,
    factor_den: int,
    out_fps: Optional[Fraction],
    num_out: int,
    sc: bool,
) -> vs.VideoNode:
    """Build a rational-factor (`factor_den > 1`) native YUV clip sharing ONE engine & PinnedPair."""
    max_k = max(1, math.ceil(factor_num / factor_den))
    (
        device,
        stream,
        model,
        run,
        pair,
        staging,
        result,
        piped,
        lookahead,
        pack_frame,
        unpack_frame,
        make_output_frame,
    ) = _build_runtime(source, kernel, profile, max_k=max_k)

    lock = Lock()
    num_src = len(source)
    cuts = _make_cuts_clip(source, sc=sc, threshold=threshold)
    cuts_right = cuts[1:] + cuts[-1] if cuts is not None else None
    lookahead_clip = right[1:] + right[-1] if lookahead else None

    clip0 = _stretch_clip(source, num_out, factor_num, factor_den, out_fps)
    clip1 = _stretch_clip(right, num_out, factor_num, factor_den, out_fps)
    deps = [clip0, clip1]
    idx_cut = -1
    idx_cut_right = -1
    idx_la = -1
    if cuts is not None:
        idx_cut = len(deps)
        deps.append(_stretch_clip(cuts, num_out, factor_num, factor_den, out_fps))
        idx_cut_right = len(deps)
        deps.append(_stretch_clip(cuts_right, num_out, factor_num, factor_den, out_fps))
    if lookahead_clip is not None:
        idx_la = len(deps)
        deps.append(_stretch_clip(lookahead_clip, num_out, factor_num, factor_den, out_fps))

    out_markers = (
        clip0.std.BlankClip(width=16, height=16, format=vs.GRAY8)
        if piped
        else None
    )
    finished = torch.cuda.Event(blocking=True)

    def _pair_rems(rn: int) -> tuple[int, ...]:
        o_start = (rn * factor_num + factor_den - 1) // factor_den
        o_end = min(num_out, ((rn + 1) * factor_num + factor_den - 1) // factor_den)
        rems = []
        for oi in range(o_start, o_end):
            r = (oi * factor_den) % factor_num
            if r != 0:
                rems.append(r)
        return tuple(rems)

    def _resolve_frame(n, f):
        if "Source" in f.props:
            return f.props["Source"]
        return f.props["Ready"]()

    @torch.inference_mode()
    def _eval_rational(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        k = n * factor_den
        real_n = k // factor_num
        rem = k % factor_num
        prev_real_n = ((n - 1) * factor_den) // factor_num if n > 0 else -1
        next_real_n = ((n + 1) * factor_den) // factor_num if n + 1 < num_out else num_src
        is_first = (n == 0) or (prev_real_n < real_n)
        is_last = (n + 1 >= num_out) or (next_real_n > real_n)
        a = f[0]
        cut_f = f[idx_cut] if idx_cut >= 0 else None
        cut_b = f[idx_cut_right] if (idx_cut_right >= 0 and real_n < num_src - 1) else None
        sc_p, sc_n = _sc_flags_for_output(
            cut_f, a, is_first_of_src=is_first, is_last_of_src=is_last, cut_next_f=cut_b
        )
        if rem == 0 or _is_cut_pair(real_n, num_src, cut_f, cut_b):
            held = _apply_sc_props_cow(a, sc_p, sc_n)
            if piped:
                m = vs.core.create_video_frame(out_markers.format, 16, 16)
                m.props["Source"] = held
                return m
            return held

        b = f[1]
        rems = _pair_rems(real_n)
        ts_tuple = tuple(r / factor_num for r in rems)
        sub_idx = rems.index(rem)

        if pair is not None:
            with lock:
                try:
                    next_is_cut = (
                        idx_cut_right >= 0
                        and bool(f[idx_cut_right].props.get("_SceneChangeNext"))
                    )
                    la_frame = (
                        f[idx_la]
                        if (idx_la >= 0 and real_n + 2 < num_src and not next_is_cut)
                        else None
                    )
                    la_idx = real_n + 2 if la_frame is not None else -1
                    res = pair.submit_pair_midpoints(
                        real_n,
                        real_n,
                        real_n + 1,
                        a,
                        b,
                        ts_tuple,
                        sub_idx,
                        pack_frame,
                        lambda: make_output_frame(a, sc_p, sc_n),
                        unpack_frame,
                        lookahead_frame=la_frame,
                        lookahead_idx=la_idx,
                    )
                except Exception:
                    pair.stream.synchronize()
                    pair.reset_state()
                    raise
            if piped:
                m = vs.core.create_video_frame(out_markers.format, 16, 16)
                m.props["Ready"] = res.result
                return m
            return res

        t_val = rem / factor_num
        if profile == "fast" and t_val != 0.5:
            raise ValueError(
                f"GMFSS profile='fast' does not support non-midpoint timestep t={t_val}"
            )
        with lock, torch.cuda.device(device), torch.cuda.stream(stream):
            try:
                pack_frame(a, 0)
                pack_frame(b, 1)
                out_gpu = run(staging[0], staging[1], t=t_val) if t_val != 0.5 else run(staging[0], staging[1])
                result.copy_(out_gpu, non_blocking=True)
                finished.record(stream)
                finished.synchronize()
                output = make_output_frame(a, sc_p, sc_n)
                unpack_frame(result, output)
                return output
            except Exception:
                stream.synchronize()
                if hasattr(run, "reset_state"):
                    run.reset_state()
                raise

    if piped:
        tokens = out_markers.std.ModifyFrame(deps, _eval_rational)
        tokens.std.SetVideoCache(mode=0)
        out_node = clip0.std.ModifyFrame(tokens, _resolve_frame)
    else:
        out_node = clip0.std.ModifyFrame(deps, _eval_rational)
    return _apply_assume_fps(out_node, out_fps)


def _fast_middle(source, right, threshold, kernel, profile):
    """Backward-compatible 2x helper returning the single midpoint clip."""
    return _fast_integer_mids(
        source, right, threshold, kernel, profile, factor_num=2, sc=True
    )[0]


def interpolate_yuv(
    source: vs.VideoNode,
    fallback: Callable[[], vs.VideoNode],
    threshold: Optional[float] = 0.2,
    kernel: str = "lanczos",
    profile: str = "fast",
    *,
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: Optional[int] = None,
    fps_den: Optional[int] = None,
    sc: bool = True,
) -> vs.VideoNode:
    """Interpolate compatible YUV420P8/P10 frames natively on CUDA; fallback cleanly otherwise.

    - Exact `1920x1080` supports all realtime profiles (`native-kernel`, `native`,
      `playback`, `fast`).
    - Any even resolution `>= 128x128` (`supports_native_sm89_resolution`) on
      `profile="native-kernel"` runs natively on SM89 CUDA Graphs (zero CPU pad/crop,
      zero RGB round-trip, exact `ceil64` Stock GMFSS geometry) when Phase C SM89
      DLLs and checkpoints are ready, falling back cleanly otherwise.
    """
    factor_num, factor_den, out_fps, num_out = _resolve_rate(
        source, factor_num, factor_den, fps_num, fps_den
    )
    _validate_profile_rate(profile, factor_num, factor_den)
    is_1080p = (source.width, source.height) == (1920, 1080)
    dynamic_sm89_candidate = (
        profile == "native-kernel"
        and supports_native_sm89_resolution(source.width, source.height)
    )
    if (
        source.format is None
        or source.format.id not in (vs.YUV420P8, vs.YUV420P10)
        or not (is_1080p or dynamic_sm89_candidate)
    ):
        return _apply_assume_fps(fallback(), out_fps)
    if len(source) == 1:
        return _hold_singleton_clip(source, num_out, out_fps, sc=sc)

    right = source[1:] + source[-1]
    setup = Lock()
    # Never assume SM89 Phase C readiness at 1080p for profile="native-kernel":
    # lazily verify GPU capability, DLLs, GridNet v2 ABI, and checkpoints so
    # missing artifacts / non-SM89 GPUs fall back cleanly to Zero-TRT PyTorchGMFSSBase.
    sm89_ready: Optional[bool] = None if profile == "native-kernel" else True

    def _native_res_ready() -> bool:
        nonlocal sm89_ready
        if sm89_ready is not None:
            return sm89_ready
        with setup:
            if sm89_ready is None:
                from .faithful import phaseC_zero_trt_ready

                sm89_ready = phaseC_zero_trt_ready(0)
        return sm89_ready

    if factor_den == 1:
        cuts = _make_cuts_clip(source, sc=sc, threshold=threshold)
        fast_mids: Optional[list[vs.VideoNode]] = None
        legacy_mids: Optional[list[vs.VideoNode]] = None

        def _make_checked_mid(step_k: int) -> vs.VideoNode:
            def choose(n: int, f: list[vs.VideoFrame]) -> vs.VideoNode:
                nonlocal fast_mids, legacy_mids
                if _compatible(f[0]) and _compatible(f[1]) and _native_res_ready():
                    with setup:
                        if fast_mids is None:
                            fast_mids = _fast_integer_mids(
                                source,
                                right,
                                threshold,
                                kernel,
                                profile,
                                factor_num=factor_num,
                                sc=sc,
                                cuts=cuts,
                            )
                    return fast_mids[step_k - 1]
                with setup:
                    if legacy_mids is None:
                        fb = _apply_assume_fps(fallback(), out_fps)
                        legacy_mids = [
                            fb.std.SelectEvery(factor_num, j)
                            for j in range(1, factor_num)
                        ]
                return legacy_mids[step_k - 1]

            return source.std.FrameEval(choose, prop_src=[source, right])

        t0_node = _tag_t0_sc_clip(source, cuts) if cuts is not None else source
        out = vs.core.std.Interleave(
            [t0_node] + [_make_checked_mid(k) for k in range(1, factor_num)]
        )
        return _apply_assume_fps(out, out_fps)

    # Rational factor (factor_den > 1, e.g. 5/2, 23.976->60fps)
    fast_clip: Optional[vs.VideoNode] = None
    legacy_clip: Optional[vs.VideoNode] = None

    def choose_rational(n: int, f: list[vs.VideoFrame]) -> vs.VideoNode:
        nonlocal fast_clip, legacy_clip
        if _compatible(f[0]) and _compatible(f[1]) and _native_res_ready():
            with setup:
                if fast_clip is None:
                    fast_clip = _fast_rational_clip(
                        source,
                        right,
                        threshold,
                        kernel,
                        profile,
                        factor_num=factor_num,
                        factor_den=factor_den,
                        out_fps=out_fps,
                        num_out=num_out,
                        sc=sc,
                    )
            return fast_clip
        with setup:
            if legacy_clip is None:
                legacy_clip = _apply_assume_fps(fallback(), out_fps)
        return legacy_clip

    p0 = _stretch_clip(source, num_out, factor_num, factor_den, out_fps)
    p1 = _stretch_clip(right, num_out, factor_num, factor_den, out_fps)
    res = p0.std.FrameEval(choose_rational, prop_src=[p0, p1])
    return _apply_assume_fps(res, out_fps)
