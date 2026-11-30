"""Playback adapter for VapourSynth clips with 4:2:0 chroma."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Lock
import weakref

import numpy as np
import torch
import vapoursynth as vs

from .color import to_rgb, to_yuv
from .model import Midpoint
from .playback_graph import PlaybackGraph


def _compatible(frame):
    p = frame.props
    return (
        p.get("_Matrix", 1) in (1, 2)
        and p.get("_FieldBased", 0) == 0
        and p.get("_ColorRange", 1) == 1
        and p.get("_ChromaLocation", 0) == 0
    )


def _fast_middle(source, right, threshold, kernel, profile):
    h, w = source.height, source.width
    depth = source.format.bits_per_sample
    dtype = torch.uint8 if depth == 8 else torch.uint16
    device = torch.device("cuda", 0)
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device, priority=-1)
        with torch.cuda.stream(stream):
            if profile == "fast":
                model = Midpoint()
                graph = PlaybackGraph
            else:
                from .faithful import LearnedGraph, make_learned_model

                model = make_learned_model(profile)
                graph = LearnedGraph
    input_dtype = getattr(model, "input_dtype", torch.float16)
    encode_output = partial(to_yuv, bits=depth, kernel=kernel)

    encode_pinned = None
    native = profile in ("native", "native-kernel")
    if native and torch.cuda.get_device_capability(device) == (8, 9):
        from .native_synthesis import NativeMidpoint

        if isinstance(model, NativeMidpoint):
            model.raw_grid_output = True
            encode_output = model.make_yuv_encoder(depth, kernel)
            encode_pinned = encode_output

    run = graph(
        model,
        lambda x: to_rgb(x, h, w, depth, kernel, dtype=input_dtype),
        encode_output,
    )
    lookahead = native and len(source) > 2
    staging = [
        torch.empty(h * w * 3 // 2, dtype=dtype, pin_memory=True)
        for _ in range(3 if lookahead else 2)
    ]
    result = torch.empty_like(staging[0], pin_memory=True)
    pair = None
    copy_planes = None
    piped = False
    if native:
        from .pinned_pair import PinnedPair
        from .plane_copy import load_copy, transfer

        copy_planes = load_copy()
        piped = profile == "native-kernel" and lookahead and copy_planes is not None
        with torch.cuda.stream(stream):
            pair = PinnedPair(
                model, run.decode, run.encode, staging, result,
                overlap_io=piped, encode_pinned=encode_pinned,
            )
        stage_addresses = [buf.data_ptr() for buf in staging]
        result_address = result.data_ptr()
    finished = torch.cuda.Event(blocking=True)

    def planes(buffer):
        flat = buffer.numpy()
        c = h * w // 4
        return (
            flat[: h * w].reshape(h, w),
            flat[h * w : h * w + c].reshape(h // 2, w // 2),
            flat[-c:].reshape(h // 2, w // 2),
        )

    inputs = [planes(buf) for buf in staging]
    outputs = planes(result)
    lock = Lock()
    # Plane zero already carries BT.709 luma, independent of chroma resampling.
    cuts = source.resize.Point(format=vs.GRAY8, range_s="limited").misc.SCDetect(
        threshold
    )
    last_index = -1
    prepared_index = -1
    cut_chain_next = -1

    def stage(frame, slot):
        if piped:
            pair.wait_host_slot(slot)
        if copy_planes is not None:
            transfer(copy_planes, stage_addresses[slot], frame, False)
        else:
            for c in range(3):
                np.copyto(inputs[slot][c], np.asarray(frame[c]))
        if piped:
            pair.upload(slot)
        return staging[slot]

    last_event = None
    if piped:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gmfss-output")
        events = [torch.cuda.Event(blocking=True) for _ in range(2)]
        pending = [None, None]
        markers = source.std.BlankClip(width=16, height=16, format=vs.GRAY8)

    def finish_copy(slot, output):
        events[slot].synchronize()
        transfer(copy_planes, pair.results[slot].data_ptr(), output, True)
        return output

    @torch.inference_mode()
    def midpoint(n, f):
        nonlocal last_index, prepared_index, cut_chain_next, last_event
        a, b, cut = f[:3]
        if n == len(source) - 1 or cut.props.get("_SceneChangeNext"):
            if piped:
                next_is_cut = n + 2 >= len(source) or bool(
                    f[4].props.get("_SceneChangeNext")
                )
                with lock:
                    sequential = last_index == n or cut_chain_next == n
                    if pair.ready and sequential:
                        if next_is_cut:
                            # Back-to-back flash cut: source[n+1] will never be interpolated.
                            last_index = prepared_index = -1
                            cut_chain_next = n + 1 if n + 2 < len(source) else -1
                        else:
                            right_staged = last_index == n and prepared_index == n
                            last_index = prepared_index = cut_chain_next = -1
                            with torch.cuda.device(device), torch.cuda.stream(stream):
                                try:
                                    if not right_staged:
                                        stage(b, pair.next_input_slot())
                                    pair.advance_endpoint()
                                    stage(f[3], pair.next_input_slot())
                                except Exception:
                                    stream.synchronize()
                                    raise
                            last_index = prepared_index = n + 1
                    else:
                        last_index = prepared_index = cut_chain_next = -1
                marker = vs.core.create_video_frame(markers.format, 16, 16)
                marker.props["Source"] = a
                return marker
            return a
        with lock, torch.cuda.device(device), torch.cuda.stream(stream):
            if piped and last_event is not None and pair.fallback is not None:
                last_event.synchronize()
            reuse_left = last_index == n
            reuse_right = reuse_left and prepared_index == n
            last_index = prepared_index = cut_chain_next = -1
            first = None if reuse_left else stage(a, 0)
            slot = pair.next_input_slot(reset=not reuse_left) if lookahead else 1
            if not reuse_right:
                stage(b, slot)
            if piped:
                out_slot = pair.left if reuse_left else 0
                previous = pending[out_slot]
                if previous is not None:
                    pending[out_slot] = None
                    previous.result()
                done = events[out_slot]
            else:
                done = finished

            try:
                if pair is None:
                    result.copy_(run(first, staging[slot]), non_blocking=True)
                else:
                    pair.submit(first)
                done.record(stream)
                if piped:
                    last_event = done

                if copy_planes is not None:
                    output = vs.core.create_video_frame(a.format, w, h)
                    try:
                        output.props.update(a.props)
                    except (TypeError, ValueError, vs.Error):
                        output = a.copy()
                if lookahead and n + 2 < len(source):
                    stage(f[3], pair.next_input_slot())
                    prepared_index = n + 1

                if piped:
                    output.props["_SceneChangePrev"] = cut.props["_SceneChangePrev"]
                    output.props["_SceneChangeNext"] = cut.props["_SceneChangeNext"]
                    marker = vs.core.create_video_frame(markers.format, 16, 16)
                    future = pool.submit(finish_copy, out_slot, output)
                    pending[out_slot] = future

                    def resolve():
                        return future.result()

                    marker.props["Ready"] = resolve
                    last_index = n + 1
                    return marker

                done.synchronize()
                if copy_planes is not None:
                    transfer(copy_planes, result_address, output, True)
                else:
                    output = a.copy()
                    for c in range(3):
                        np.copyto(np.asarray(output[c]), outputs[c])
                output.props["_SceneChangePrev"] = cut.props["_SceneChangePrev"]
                output.props["_SceneChangeNext"] = cut.props["_SceneChangeNext"]
                last_index = n + 1
                return output
            except Exception:
                # A later request must restart the endpoint pair after a failed submit.
                last_index = prepared_index = cut_chain_next = -1
                stream.synchronize()
                raise

    dependencies = [source, right, cuts]
    if lookahead:
        dependencies.append(right[1:] + right[-1])
    if piped:
        dependencies.append(cuts[1:] + cuts[-1])
        weakref.finalize(midpoint, pool.shutdown, wait=False)

        def resolve_frame(n, f):
            if "Source" in f.props:
                return f.props["Source"]
            return f.props["Ready"]()
        tokens = markers.std.ModifyFrame(dependencies, midpoint)
        tokens.std.SetVideoCache(mode=0)
        return source.std.ModifyFrame(tokens, resolve_frame)
    return source.std.ModifyFrame(dependencies, midpoint)


def interpolate_yuv(source, fallback, threshold=0.2, kernel="lanczos", profile="fast"):
    """Double compatible frames on CUDA. Build the original graph on demand for other inputs."""
    if (
        (source.width, source.height) != (1920, 1080)
        or source.format is None
        or source.format.id not in (vs.YUV420P8, vs.YUV420P10)
    ):
        return fallback()
    if len(source) == 1:
        return vs.core.std.Interleave([source, source])
    right = source[1:] + source[-1]
    fast = legacy = None
    setup = Lock()

    def choose(n, f):
        nonlocal fast, legacy
        if _compatible(f[0]) and _compatible(f[1]):
            with setup:
                if fast is None:
                    fast = _fast_middle(source, right, threshold, kernel, profile)
            return fast
        with setup:
            if legacy is None:
                legacy = fallback().std.SelectEvery(2, 1)
        return legacy

    middle = source.std.FrameEval(choose, prop_src=[source, right])
    return vs.core.std.Interleave([source, middle])
