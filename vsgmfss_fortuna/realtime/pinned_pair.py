"""Multi-factor CUDA Graph driver replaying GMFSS pairs between mapped pinned host buffers.

Phase C Multi-Factor & Astra-Hardened Architecture:
- `prepare[0..1]`, `shared[0..1]` (Motion + MetricNet ONCE per pair), and `k` sequential
  `synth[bank][j]` CUDA Graphs (for `k = 1, 2, 3, ...` midpoints `t_1..t_k` on ONE
  `graph_pool_handle()`, zero cross-`t` corruption, dynamic 4-byte `d_t` update for
  zero-fallback rational rates like `23.976 -> 60fps`).
- Per-frame completion events `synth_events[bank][j]` allow the 1-worker AVX2 unpack
  thread to unpack midpoint `j` immediately while the GPU synthesizes midpoint `j+1`
  or prepares the next source pair on the alternate bank.
- Full Astra hardening:
  * `_submit_lock` + single serialized compute stream with event bridging (`_bridge_enter`
    / `_bridge_exit`) and in-flight mapped-owner retention (`last_event`, `synchronize()`).
  * Zero-initialized device slots + non-destructive isolated-scratch lazy graph capture.
  * Strict mapped pinned-host / CUDA output buffer validation (`mapped_output_verified`).
  * Full `_drain_bank_pending(bank)` draining ALL pending AVX2 unpack futures before
    releasing a bank or re-raising the first exception + safe `reset_state()`.
  * 100% backward compatible with existing 2x `PinnedPair` callers.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from threading import RLock
from typing import Callable, Optional
import warnings
import weakref

import numpy as np
import torch

from .faithful import LearnedGraph
from .native_synthesis import validate_yuv_output_buffer


def _finalize_pinned_pair(
    lock: RLock,
    device: torch.device,
    stream: torch.cuda.Stream,
    upload_stream: Optional[torch.cuda.Stream],
    synth_events: list[list[torch.cuda.Event]],
    inflight_outputs: deque,
    pool: Optional[ThreadPoolExecutor],
    held_buffers: list,
) -> None:
    """Cycle-free teardown fencing all GPU writes & unpack futures BEFORE freeing pinned storage."""
    with lock:
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                with torch.cuda.device(device):
                    for bank_evs in synth_events:
                        for ev in bank_evs:
                            ev.synchronize()
                    while inflight_outputs:
                        ev, _owners = inflight_outputs.popleft()
                        ev.synchronize()
                    stream.synchronize()
                    if upload_stream is not None:
                        upload_stream.synchronize()
        except Exception:
            inflight_outputs.clear()
        if pool is not None:
            pool.shutdown(wait=True)
        held_buffers.clear()


class PinnedPair:
    _last_instance: Optional[weakref.ref] = None

    @classmethod
    def last_instance(cls) -> Optional["PinnedPair"]:
        """Return the most recently created live `PinnedPair` instance (for telemetry/tests)."""
        ref = cls._last_instance
        return ref() if ref is not None else None

    def __init__(
        self,
        model,
        decode,
        encode,
        staging,
        result,
        *,
        overlap_io: bool = False,
        encode_pinned=None,
        max_k: int = 1,
        bits: Optional[int] = None,
        kernel: str = "lanczos",
        stream: Optional[torch.cuda.Stream] = None,
        copy_planes=None,
        piped: Optional[bool] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        use_cuda_graph: Optional[bool] = None,
    ):
        self.model = model
        self.decode = decode
        self.encode = encode
        self.encode_pinned = encode_pinned if (overlap_io or getattr(model, "uses_phaseC_gridnet", False)) else None
        self.staging = list(staging)
        self.kernel = str(kernel)
        if bits is not None:
            self.bits = int(bits)
        else:
            self.bits = 8 if result.dtype == torch.uint8 else 10
        if (height is None) != (width is None):
            raise ValueError("PinnedPair requires both height and width or neither")
        if height is not None and width is not None:
            if (
                isinstance(height, bool)
                or isinstance(width, bool)
                or not isinstance(height, int)
                or not isinstance(width, int)
                or height <= 0
                or width <= 0
                or (height % 2) != 0
                or (width % 2) != 0
            ):
                raise ValueError(
                    f"PinnedPair requires positive even (height, width), got ({height!r}, {width!r})"
                )
            self.height = height
            self.width = width
        else:
            self.height = int(getattr(model, "height", 1080))
            self.width = int(getattr(model, "width", 1920))
        self.max_k = max(1, int(max_k))

        self.device = getattr(model, "geometry_device", None)
        if self.device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.device_index = (
            self.device.index if self.device.index is not None else torch.cuda.current_device()
        )

        with torch.cuda.device(self.device):
            if stream is not None:
                self.stream = stream
            else:
                cur = torch.cuda.current_stream(self.device)
                self.stream = (
                    torch.cuda.Stream(device=self.device, priority=-1)
                    if int(cur.cuda_stream) == 0
                    else cur
                )

        self._submit_lock = RLock()
        self._inflight_outputs: deque[tuple[torch.cuda.Event, tuple[object, ...]]] = deque()
        self._last_event: Optional[torch.cuda.Event] = None
        self._graph_pool = None

        self.ready = False
        self.fallback = None
        self.graph_fallback_count = 0
        if use_cuda_graph is None:
            env_cg = os.environ.get("GMFSS_CUDA_GRAPH", "").strip().lower()
            self.use_cuda_graph = env_cg in ("1", "true", "yes")
        else:
            self.use_cuda_graph = bool(use_cuda_graph)
        self.mapped_output_verified = False
        self.uses_mapped_output = False
        self.left = 0

        self.overlap_io = bool(overlap_io)
        self.copy_planes = copy_planes
        self.piped = bool(overlap_io if piped is None else (piped and copy_planes is not None))
        self.direct_reset = self.overlap_io and len(self.staging) == 3

        # Allocate double-buffered multi-timestep pinned output banks:
        #   bank 0..1 x midpoint 0..max_k-1 (always distinct bank 0 vs bank 1 so bank 1
        #   never aliases/overwrites bank 0 even when overlap_io=False).
        out0 = result
        out1 = torch.empty_like(result, pin_memory=True)
        self.batch_results: list[list[torch.Tensor]] = [[out0], [out1]]
        for bank in range(2):
            while len(self.batch_results[bank]) < self.max_k:
                self.batch_results[bank].append(torch.empty_like(result, pin_memory=True))
        self.results: list[torch.Tensor] = [self.batch_results[0][0], self.batch_results[1][0]]

        # Zero-initialized device staging slots + async upload stream (Astra P1 #3).
        self.inputs: Optional[list[torch.Tensor]] = None
        self.dev_inputs: Optional[list[torch.Tensor]] = None
        with torch.cuda.device(self.device):
            self.synth_events: list[list[torch.cuda.Event]] = [
                [torch.cuda.Event(blocking=True) for _ in range(self.max_k)]
                for _ in range(2)
            ]
            self._d_t_slots: list[list[torch.Tensor]] = [
                [
                    torch.tensor([0.5], dtype=torch.float32, device=self.device)
                    for _ in range(self.max_k)
                ]
                for _ in range(2)
            ]
            self._h_t_slots: list[list[torch.Tensor]] = [
                [
                    torch.tensor([0.5], dtype=torch.float32, pin_memory=True)
                    for _ in range(self.max_k)
                ]
                for _ in range(2)
            ]
            self._t_copy_events: list[list[torch.cuda.Event]] = [
                [torch.cuda.Event(blocking=False) for _ in range(self.max_k)]
                for _ in range(2)
            ]
            self._t_copy_used: list[list[bool]] = [[False] * self.max_k for _ in range(2)]
            self._d_t_last_val: list[list[float]] = [[0.5] * self.max_k for _ in range(2)]
            self._captured_t: list[list[float]] = [[0.5] * self.max_k for _ in range(2)]

            if self.overlap_io:
                device_staging = self.staging[1:] if self.direct_reset else self.staging
                # Zero-init device input buffers so every slot holds finite values from birth.
                self.dev_inputs = [
                    torch.zeros_like(x, device=self.device) for x in device_staging
                ]
                self.inputs = list(self.dev_inputs)
                self.upload_stream = torch.cuda.Stream(device=self.device)
                self.upload_stream.wait_stream(self.stream)
                for buf in self.dev_inputs:
                    buf.record_stream(self.upload_stream)
                self.upload_events = [torch.cuda.Event(blocking=True) for _ in self.staging]
                self.dev_upload_events = [
                    torch.cuda.Event(blocking=False) for _ in self.dev_inputs
                ]
                self.consumed = [torch.cuda.Event(blocking=False) for _ in self.dev_inputs]
                self.consumed_events = list(self.consumed)
                if self.direct_reset:
                    # A restart (slot 0) and even endpoint (slot 1) share dev_inputs[0]
                    # while keeping distinct host DMA upload_events[0..2].
                    self.inputs.insert(0, self.dev_inputs[0])
                    self.consumed.insert(0, self.consumed_events[0])

        # Slot / cache tracking for multi-factor & lookahead reuse
        self._host_rr: int = 0
        self.slot_frame_idx: list[int] = [-1, -1]
        self.staged_frame_idx: list[int] = [-1, -1]
        self._bank_key: list[Optional[tuple]] = [None, None]
        self._bank_pending: list[list] = [[], []]
        self._staging_ptrs: list[int] = [int(b.data_ptr()) for b in self.staging]

        # Graph containers (populated lazily by _capture())
        self.endpoints = None
        self._shared_outputs = None
        self.reset = None
        self.prepare: list[torch.cuda.CUDAGraph] = []
        self.shared: list[torch.cuda.CUDAGraph] = []
        self.synth: list[list[torch.cuda.CUDAGraph]] = [[], []]
        self.finish: list[torch.cuda.CUDAGraph] = []  # legacy alias: None / unused when split
        self._supports_dynamic_dt = bool(getattr(model, "supports_dynamic_dt", False))
        self._use_direct_yuv = bool(
            getattr(model, "uses_phaseC_gridnet", False)
            and hasattr(model, "synthesize_at")
            and getattr(model, "raw_grid_output", False)
        )

        # 1-worker AVX2 unpack executor when piped=True
        self.pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="gmfss-output")
            if self.piped
            else None
        )
        # Keep strong references to mapped pinned buffers in a cycle-free finalizer
        # so GC fences all GPU writes and drains pool(wait=True) before freeing pinned memory.
        self._held_buffers: list[object] = [self.batch_results, self.staging, self._h_t_slots]
        self._finalizer = weakref.finalize(
            self,
            _finalize_pinned_pair,
            self._submit_lock,
            self.device,
            self.stream,
            getattr(self, "upload_stream", None),
            self.synth_events,
            self._inflight_outputs,
            self.pool,
            self._held_buffers,
        )

        PinnedPair._last_instance = weakref.ref(self)

    # ------------------------------------------------------------------
    # Stream bridging, lifetime tracking & buffer validation (Astra P1)
    # ------------------------------------------------------------------
    @property
    def last_event(self) -> Optional[torch.cuda.Event]:
        """Most recent completion CUDA event recorded on `self.stream`."""
        return self._last_event

    def synchronize(self) -> None:
        """Wait for all work on `self.stream` and release retained mapped-pinned owners."""
        with self._submit_lock:
            self.stream.synchronize()
            self._inflight_outputs.clear()

    def _prune_inflight(self) -> None:
        while self._inflight_outputs and self._inflight_outputs[0][0].query():
            self._inflight_outputs.popleft()

    def _same_stream(self, caller_stream: Optional[torch.cuda.Stream]) -> bool:
        if caller_stream is None:
            return True
        if caller_stream.device.index != self.device_index:
            raise ValueError(
                f"Stream device cuda:{caller_stream.device.index} != device cuda:{self.device_index}"
            )
        return int(caller_stream.cuda_stream) == int(self.stream.cuda_stream)

    def _bridge_enter(self, caller_stream: Optional[torch.cuda.Stream]) -> bool:
        if self._same_stream(caller_stream):
            return False
        ev_in = torch.cuda.Event(blocking=False)
        ev_in.record(caller_stream)
        self.stream.wait_event(ev_in)
        return True

    def _bridge_exit(
        self,
        caller_stream: Optional[torch.cuda.Stream],
        bridged: bool,
        *,
        pinned_owners: tuple[object, ...] = (),
        record_event: bool = False,
    ) -> Optional[torch.cuda.Event]:
        if not bridged and not pinned_owners and not record_event:
            return None
        done_ev = torch.cuda.Event(blocking=False)
        done_ev.record(self.stream)
        self._last_event = done_ev
        if bridged and caller_stream is not None:
            caller_stream.wait_event(done_ev)
        if pinned_owners:
            self._inflight_outputs.append((done_ev, pinned_owners))
        return done_ev

    def validate_output_buffer(self, dest: torch.Tensor) -> tuple[bool, int]:
        """Validate a packed YUV output buffer (CUDA or mapped pinned host)."""
        return validate_yuv_output_buffer(
            dest,
            self.bits,
            self.device,
            height=self.height,
            width=self.width,
            verify_mapped=True,
        )

    def _verify_all_mapped_outputs(self) -> bool:
        """Verify all allocated pinned host output buffers are mapped-accessible on CUDA."""
        if not (self._use_direct_yuv or self.encode_pinned is not None):
            self.mapped_output_verified = False
            self.uses_mapped_output = False
            return False
        for bank in range(2):
            for buf in self.batch_results[bank]:
                is_pinned, _ = validate_yuv_output_buffer(
                    buf,
                    self.bits,
                    self.device,
                    height=self.height,
                    width=self.width,
                    verify_mapped=True,
                )
                if not is_pinned:
                    self.mapped_output_verified = False
                    self.uses_mapped_output = False
                    return False
        self.mapped_output_verified = True
        self.uses_mapped_output = True
        return True

    # ------------------------------------------------------------------
    # Bank pending drain & reset safety (Astra P2)
    # ------------------------------------------------------------------
    def _drain_bank_pending(self, bank: int) -> None:
        """Drain EVERY pending CPU unpack future on `bank` before releasing it."""
        pending = self._bank_pending[bank]
        if not pending:
            return
        first_exc: Optional[BaseException] = None
        for fut in pending:
            try:
                fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        self._bank_pending[bank] = []
        if first_exc is not None:
            raise first_exc

    def _drain_all_pending_quiet(self) -> None:
        """Fence all in-flight CPU unpack futures across both banks without raising."""
        for bank in range(2):
            pending = self._bank_pending[bank]
            if pending:
                for fut in pending:
                    try:
                        fut.result()
                    except BaseException:
                        pass
                self._bank_pending[bank] = []

    def _fence_gpu_writes_locked(self) -> None:
        """Synchronize all GPU streams and completion events targeting pinned buffers (caller holds _submit_lock)."""
        with torch.cuda.device(self.device):
            for bank_evs in self.synth_events:
                for ev in bank_evs:
                    ev.synchronize()
            while self._inflight_outputs:
                ev, _owners = self._inflight_outputs.popleft()
                ev.synchronize()
            self.stream.synchronize()
            if self.overlap_io and hasattr(self, "upload_stream"):
                self.upload_stream.synchronize()
            self._last_event = None

    def reset_state(self) -> None:
        """Fence GPU streams, drain pending unpack futures, and clear cached endpoint/bank state."""
        with self._submit_lock:
            self._fence_gpu_writes_locked()
            self._drain_all_pending_quiet()
            self.slot_frame_idx = [-1, -1]
            self.staged_frame_idx = [-1, -1]
            self._bank_key = [None, None]
            self.left = 0
            if not getattr(self, "use_cuda_graph", False):
                self.endpoints = [None, None]

    def shutdown(self) -> None:
        """Serialize teardown with submissions, fence all GPU writes, and drain unpack workers."""
        with self._submit_lock:
            self._fence_gpu_writes_locked()
            self._drain_all_pending_quiet()
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            fin = getattr(self, "_finalizer", None)
            if fin is not None and fin.alive:
                fin.detach()
            self._held_buffers.clear()

    # ------------------------------------------------------------------
    # Host <-> Device staging (unified for Mode 1 legacy 2x & Mode 2 multi-factor)
    # ------------------------------------------------------------------
    def _dev_slot_for(self, slot: int) -> int:
        if self.direct_reset:
            return 0 if slot in (0, 1) else 1
        return slot

    def wait_host_slot(self, slot: int) -> None:
        self.upload_events[slot].synchronize()

    def upload(self, slot: int) -> None:
        """Enqueue async H2D from `staging[slot]` into its device input buffer."""
        dev_slot = self._dev_slot_for(slot)
        with torch.cuda.device(self.device), torch.cuda.stream(self.upload_stream):
            self.upload_stream.wait_event(self.consumed_events[dev_slot])
            self.dev_inputs[dev_slot].copy_(self.staging[slot], non_blocking=True)
            self.upload_events[slot].record(self.upload_stream)
            self.dev_upload_events[dev_slot].record(self.upload_stream)

    def _pick_host_slot(self) -> int:
        n_host = len(self.staging)
        h_slot = self._host_rr
        self._host_rr = (self._host_rr + 1) % n_host
        if self.overlap_io:
            self.upload_events[h_slot].synchronize()
        return h_slot

    def stage_frame_async(
        self,
        frame,
        frame_idx: int,
        dev_slot: int,
        pack_fn: Callable[[object, int], None],
    ) -> None:
        """Pack a VapourSynth frame into a free pinned host slot and enqueue async H2D."""
        if self.overlap_io:
            h_slot = self._pick_host_slot()
            pack_fn(frame, h_slot)
            with torch.cuda.device(self.device), torch.cuda.stream(self.upload_stream):
                self.upload_stream.wait_event(self.consumed_events[dev_slot])
                self.dev_inputs[dev_slot].copy_(self.staging[h_slot], non_blocking=True)
                self.upload_events[h_slot].record(self.upload_stream)
                self.dev_upload_events[dev_slot].record(self.upload_stream)
        else:
            # Non-overlapped path: fence GPU stream BEFORE packing into the shared host staging
            # slot so any in-flight H2D copy in prepare[0]/prepare[1] has finished reading it.
            self.stream.synchronize()
            target_slot = self.input_slot(dev_slot)
            pack_fn(frame, target_slot)
        self.staged_frame_idx[dev_slot] = frame_idx

    def _prepare_slot(self, device_input, slot: int):
        if self.inputs is None:
            device_input.copy_(self.staging[slot], non_blocking=True)
            src = device_input
        else:
            src = self.inputs[slot]
        return self.model.prepare(self.decode(src))

    def _run_synth_body(
        self,
        a,
        b,
        shared,
        dest: torch.Tensor,
        t_val: float,
        d_t: Optional[torch.Tensor],
    ) -> None:
        """Invoke model synthesis writing directly into mapped `dest` (or copying via encode)."""
        if self._use_direct_yuv:
            self.model.synthesize_at(
                a,
                b,
                shared,
                t=t_val,
                dest=dest,
                bits=self.bits,
                kernel=self.kernel,
                d_t=d_t,
            )
            return

        if hasattr(self.model, "synthesize_at"):
            image = self.model.synthesize_at(a, b, shared, t=t_val, d_t=d_t)
        else:
            image = self.model(a, b)

        if self.encode_pinned is not None:
            self.encode_pinned(image, dest=dest)
        else:
            dest.copy_(self.encode(image), non_blocking=True)

    # ------------------------------------------------------------------
    # Non-Destructive Lazy Capture & Dynamic k-Extension (1 graph_pool_handle)
    # ------------------------------------------------------------------
    def _ensure_k_buffers(self, needed_k: int) -> None:
        if needed_k <= self.max_k:
            return
        with torch.cuda.device(self.device):
            tmpl = self.batch_results[0][0]
            for bank in range(2):
                while len(self.batch_results[bank]) < needed_k:
                    buf = torch.empty_like(tmpl, pin_memory=True)
                    if self._use_direct_yuv or self.encode_pinned is not None:
                        validate_yuv_output_buffer(
                            buf,
                            self.bits,
                            self.device,
                            height=self.height,
                            width=self.width,
                            verify_mapped=True,
                        )
                    self.batch_results[bank].append(buf)
                    self.synth_events[bank].append(torch.cuda.Event(blocking=True))
                    self._d_t_slots[bank].append(
                        torch.tensor([0.5], dtype=torch.float32, device=self.device)
                    )
                    self._h_t_slots[bank].append(
                        torch.tensor([0.5], dtype=torch.float32, pin_memory=True)
                    )
                    self._t_copy_events[bank].append(torch.cuda.Event(blocking=False))
                    self._t_copy_used[bank].append(False)
                    self._d_t_last_val[bank].append(0.5)
                    self._captured_t[bank].append(0.5)
        self.max_k = needed_k

    def _capture_synth_slot(self, bank: int, j: int) -> torch.cuda.CUDAGraph:
        """Capture `synth[bank][j]` on the shared graph pool (recording only; non-destructive)."""
        g = torch.cuda.CUDAGraph()
        dt_arg = self._d_t_slots[bank][j] if self._supports_dynamic_dt else None
        t_default = float(self._d_t_last_val[bank][j])
        self._captured_t[bank][j] = t_default
        with torch.cuda.graph(
            g,
            pool=self._graph_pool,
            stream=self.stream,
            capture_error_mode="thread_local",
        ):
            self._run_synth_body(
                self.endpoints[bank],
                self.endpoints[1 - bank],
                self._shared_outputs[bank],
                self.batch_results[bank][j],
                t_default,
                dt_arg,
            )
        return g

    def _ensure_k_graphs(self, needed_k: int) -> None:
        self._ensure_k_buffers(needed_k)
        if not self.ready or not self.use_cuda_graph:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            captured_any = False
            for bank in range(2):
                while len(self.synth[bank]) < needed_k:
                    j = len(self.synth[bank])
                    self.synth[bank].append(self._capture_synth_slot(bank, j))
                    captured_any = True
            if captured_any:
                self.stream.synchronize()

    def _capture(self) -> None:
        """Initialize eager execution or warm up and capture CUDA graphs.

        Never mutates live staged inputs `self.dev_inputs` or `self.staging` or `self.batch_results`.
        """
        with self._submit_lock:
            if self.ready:
                return
            if not self.use_cuda_graph:
                with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                    if self._use_direct_yuv or self.encode_pinned is not None:
                        try:
                            self._verify_all_mapped_outputs()
                        except ValueError:
                            self.mapped_output_verified = False
                            if not self._use_direct_yuv:
                                self.encode_pinned = None
                    if self.inputs is None and getattr(self, "device_input", None) is None:
                        self.device_input = torch.zeros_like(self.staging[0], device=self.device)
                self.endpoints = [None, None]
                self.ready = True
                return
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                # 1. Isolated scratch warmup (Astra P1 #3: zero mutation of live slots)
                dummy_in = torch.zeros_like(self.staging[0], device=self.device)
                dummy_out = torch.empty_like(self.batch_results[0][0], device=self.device)
                dummy_dt = (
                    torch.tensor([0.5], dtype=torch.float32, device=self.device)
                    if self._supports_dynamic_dt
                    else None
                )
                a = self.model.prepare(self.decode(dummy_in))
                b = self.model.prepare(self.decode(dummy_in))
                shared = (
                    self.model.run_shared(a, b)
                    if hasattr(self.model, "run_shared")
                    else None
                )
                # Verify mapped pinned-host output resolution (read-only pointer query)
                if self._use_direct_yuv or self.encode_pinned is not None:
                    try:
                        self._verify_all_mapped_outputs()
                    except ValueError:
                        self.mapped_output_verified = False
                        if not self._use_direct_yuv:
                            self.encode_pinned = None

                self._run_synth_body(a, b, shared, dummy_out, 0.5, dummy_dt)
                self.stream.synchronize()
                del a, b, shared, dummy_in, dummy_out, dummy_dt

                # 2. Capture prepare[0], prepare[1] (and reset when not direct_reset)
                #    WITHOUT sharing a pool (each gets its own private graph pool) so
                #    prepare[0]'s transient scratch can NEVER alias endpoints[1] (or
                #    vice versa). Then create ONE separate `pool` for shared[0..1] +
                #    synth[bank][j] (disjoint from both prepare pools, with both
                #    _shared_outputs[0..1] kept live before any synth capture).
                device_input = (
                    torch.zeros_like(self.staging[0], device=self.device)
                    if self.inputs is None
                    else None
                )
                if device_input is not None:
                    self.device_input = device_input

                endpoints = []
                prepare = []
                for i in range(2):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        g,
                        stream=self.stream,
                        capture_error_mode="thread_local",
                    ):
                        endpoint = self._prepare_slot(device_input, self.input_slot(i))
                    prepare.append(g)
                    endpoints.append(endpoint)
                self.endpoints = endpoints
                self.prepare = prepare

                if self.direct_reset:
                    self.reset = prepare[0]
                else:
                    reset = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        reset,
                        stream=self.stream,
                        capture_error_mode="thread_local",
                    ):
                        first = self._prepare_slot(device_input, 0)
                        for dest_t, src_t in zip(endpoints[0], first, strict=True):
                            dest_t.copy_(src_t)
                    self.reset = reset

                pool = torch.cuda.graph_pool_handle()
                self._graph_pool = pool

                shared_graphs = []
                shared_outputs = []
                for bank in range(2):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        g, pool=pool, stream=self.stream, capture_error_mode="thread_local"
                    ):
                        if hasattr(self.model, "run_shared"):
                            sh = self.model.run_shared(
                                endpoints[bank], endpoints[1 - bank]
                            )
                        else:
                            sh = None
                    shared_graphs.append(g)
                    shared_outputs.append(sh)
                self.shared = shared_graphs
                self._shared_outputs = shared_outputs

                synth_graphs: list[list[torch.cuda.CUDAGraph]] = [[], []]
                for bank in range(2):
                    for j in range(self.max_k):
                        synth_graphs[bank].append(self._capture_synth_slot(bank, j))
                self.synth = synth_graphs
                self.stream.synchronize()
                self.ready = True

    def capture_graphs(self, max_k: Optional[int] = None) -> None:
        """Eagerly capture all CUDA graphs up to `max_k` (non-destructive)."""
        with self._submit_lock:
            if max_k is not None and int(max_k) > self.max_k:
                self._ensure_k_buffers(int(max_k))
            if not self.ready:
                self._capture()
            elif max_k is not None:
                self._ensure_k_graphs(int(max_k))

    def _update_dt_and_replay_synth(self, bank: int, j: int, t_val: float) -> None:
        """Update 4B device `d_t` only if changed, replay `synth[bank][j]`, record per-frame event."""
        tf = float(t_val)
        if not math.isfinite(tf) or tf < 0.0 or tf > 1.0:
            raise ValueError(f"Expected finite timestep t in [0, 1], got {t_val!r}")
        if self._supports_dynamic_dt:
            if self._d_t_last_val[bank][j] != tf:
                ev_t = self._t_copy_events[bank][j]
                if self._t_copy_used[bank][j] and not ev_t.query():
                    ev_t.synchronize()
                self._h_t_slots[bank][j][0] = tf
                self._d_t_slots[bank][j].copy_(self._h_t_slots[bank][j], non_blocking=True)
                ev_t.record(self.stream)
                self._t_copy_used[bank][j] = True
                self._d_t_last_val[bank][j] = tf
            self.synth[bank][j].replay()
            self.synth_events[bank][j].record(self.stream)
            return

        # Fallback when a model does not opt into device-side d_t
        if tf == self._captured_t[bank][j]:
            self.synth[bank][j].replay()
        else:
            self.graph_fallback_count += 1
            self._run_synth_body(
                self.endpoints[bank],
                self.endpoints[1 - bank],
                self._shared_outputs[bank],
                self.batch_results[bank][j],
                tf,
                None,
            )
        self.synth_events[bank][j].record(self.stream)

    # ------------------------------------------------------------------
    # Multi-Factor Slot Resolution & Pair Submission (Mode 2)
    # ------------------------------------------------------------------
    def ensure_prepared(
        self,
        frame,
        frame_idx: int,
        dev_slot: int,
        pack_fn: Callable[[object, int], None],
    ) -> None:
        """Ensure GPU endpoint `dev_slot` holds prepared features for `frame_idx`."""
        if self.slot_frame_idx[dev_slot] == frame_idx:
            return
        if not self.ready and self.fallback is None:
            if self.overlap_io:
                self.upload_stream.synchronize()
            try:
                self._capture()
            except RuntimeError as exc:
                self._handle_capture_failure(exc)
        if self.fallback is not None:
            return
        if self.staged_frame_idx[dev_slot] != frame_idx:
            self.stage_frame_async(frame, frame_idx, dev_slot, pack_fn)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            if self.overlap_io:
                self.stream.wait_event(self.dev_upload_events[dev_slot])
            if self.use_cuda_graph:
                self.prepare[dev_slot].replay()
            else:
                with torch.no_grad():
                    self.endpoints[dev_slot] = self._prepare_slot(
                        getattr(self, "device_input", None), self.input_slot(dev_slot)
                    )
            if self.overlap_io:
                self.consumed_events[dev_slot].record(self.stream)
        self.slot_frame_idx[dev_slot] = frame_idx

    def resolve_pair_slots(
        self,
        s0: int,
        s1: int,
        f0,
        f1,
        pack_fn: Callable[[object, int], None],
    ) -> tuple[int, int]:
        """Prepare `(s0, s1)` into GPU endpoints `(0, 1)` with maximal endpoint reuse."""
        if self.slot_frame_idx[0] == s0 and self.slot_frame_idx[1] == s1:
            return 0, 1
        if self.slot_frame_idx[1] == s0 and self.slot_frame_idx[0] == s1:
            return 1, 0

        if self.slot_frame_idx[0] == s0:
            a = 0
        elif self.slot_frame_idx[1] == s0:
            a = 1
        elif self.slot_frame_idx[0] == s1 or self.staged_frame_idx[0] == s1:
            a = 1
        elif self.slot_frame_idx[1] == s1 or self.staged_frame_idx[1] == s1:
            a = 0
        elif self.staged_frame_idx[0] == s0:
            a = 0
        elif self.staged_frame_idx[1] == s0:
            a = 1
        else:
            a = 0
        b = 1 - a

        if not self.ready and self.fallback is None:
            if self.overlap_io:
                self.upload_stream.synchronize()
            try:
                self._capture()
            except RuntimeError as exc:
                self._handle_capture_failure(exc)

        self.ensure_prepared(f0, s0, a, pack_fn)
        self.ensure_prepared(f1, s1, b, pack_fn)
        return a, b

    def prefetch_next(
        self,
        next_frame,
        next_idx: int,
        evict_slot: int,
        pack_fn: Callable[[object, int], None],
    ) -> None:
        """Overlap H2D upload of `next_frame` into `dev_inputs[evict_slot]`."""
        if not self.overlap_io:
            return
        if self.staged_frame_idx[evict_slot] == next_idx:
            return
        if self.slot_frame_idx[evict_slot] == next_idx:
            return
        self.stage_frame_async(next_frame, next_idx, evict_slot, pack_fn)

    def _handle_capture_failure(self, exc: RuntimeError) -> None:
        self.graph_fallback_count += 1
        warnings.warn(
            f"GMFSS pinned graph unavailable, using fallback inference: {exc}"
        )
        self.endpoints = None
        self._shared_outputs = None
        self.__dict__.pop("device_input", None)
        self.fallback = LearnedGraph(self.model, self.decode, self.encode)

    def submit_pair_midpoints(
        self,
        pair_idx: int,
        s0: int,
        s1: int,
        f0,
        f1,
        ts: tuple[float, ...],
        sub_idx: int,
        pack_fn: Callable[[object, int], None],
        make_output_fn: Callable[[], object],
        unpack_fn: Callable[[torch.Tensor, object], None],
        *,
        lookahead_frame=None,
        lookahead_idx: int = -1,
        caller_stream: Optional[torch.cuda.Stream] = None,
    ):
        """Compute all `k` midpoints `ts` for `(s0, s1)` sharing ONE `shared[bank]` run.

        - Double-buffers 2 mapped pinned output banks keyed by `(pair_idx, ts)`.
        - Records per-midpoint `synth_events[bank][j]` so AVX2 unpack of midpoint `j`
          starts immediately while the GPU executes midpoint `j+1`.
        - Drains ALL pending unpack futures on `bank` via `_drain_bank_pending(bank)`
          before reusing `bank`.
        """
        k = len(ts)
        key = (int(pair_idx), tuple(float(t) for t in ts))

        with self._submit_lock:
            self._prune_inflight()
            if self._bank_key[0] == key:
                bank = 0
            elif self._bank_key[1] == key:
                bank = 1
            else:
                if not self.ready and self.fallback is None:
                    if self.overlap_io:
                        self.upload_stream.synchronize()
                    try:
                        self._ensure_k_buffers(k)
                        self._capture()
                    except RuntimeError as exc:
                        self._handle_capture_failure(exc)

                if self.fallback is not None:
                    # Fallback path (graph capture failed): prepare (A, B) & run_shared ONCE per pair.
                    bank = 0
                    self._drain_bank_pending(bank)
                    self._bank_key[bank] = None
                    self._ensure_k_buffers(k)
                    with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                        self.stream.synchronize()
                        bridged = self._bridge_enter(caller_stream)
                        pack_fn(f0, 0)
                        pack_fn(f1, 1)
                        outs = self.fallback.infer_batch(
                            self.staging[0], self.staging[1], key[1]
                        )
                        for j, out in enumerate(outs):
                            self.batch_results[bank][j].copy_(out, non_blocking=True)
                            self.synth_events[bank][j].record(self.stream)
                        self._bridge_exit(caller_stream, bridged, record_event=True)
                    self._bank_key[bank] = key
                else:
                    if self.use_cuda_graph:
                        if k > len(self.synth[0]):
                            self._ensure_k_graphs(k)
                    else:
                        self._ensure_k_buffers(k)
                    left_slot, right_slot = self.resolve_pair_slots(s0, s1, f0, f1, pack_fn)
                    bank = left_slot
                    # Astra P2: Drain EVERY pending AVX2 unpack future on `bank` before GPU writes it!
                    self._drain_bank_pending(bank)
                    self._bank_key[bank] = None
                    self.left = right_slot

                    with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                        bridged = self._bridge_enter(caller_stream)
                        if self.use_cuda_graph:
                            self.shared[bank].replay()
                            for j, t_val in enumerate(key[1]):
                                self._update_dt_and_replay_synth(bank, j, t_val)
                        else:
                            with torch.no_grad():
                                a_ep = self.endpoints[left_slot]
                                b_ep = self.endpoints[right_slot]
                                sh = (
                                    self.model.run_shared(a_ep, b_ep)
                                    if hasattr(self.model, "run_shared")
                                    else None
                                )
                                for j, t_val in enumerate(key[1]):
                                    tf = float(t_val)
                                    if not math.isfinite(tf) or tf < 0.0 or tf > 1.0:
                                        raise ValueError(
                                            f"Expected finite timestep t in [0, 1], got {t_val!r}"
                                        )
                                    self._run_synth_body(
                                        a_ep,
                                        b_ep,
                                        sh,
                                        self.batch_results[bank][j],
                                        tf,
                                        None,
                                    )
                                    self.synth_events[bank][j].record(self.stream)
                        self._bridge_exit(caller_stream, bridged, record_event=True)

                    self._bank_key[bank] = key
                    # Overlap H2D upload of lookahead frame into `left_slot` (already consumed by prepare!)
                    if lookahead_frame is not None and lookahead_idx >= 0:
                        self.prefetch_next(lookahead_frame, lookahead_idx, left_slot, pack_fn)

            output_frame = make_output_fn()
            buf = self.batch_results[bank][sub_idx]
            ev = self.synth_events[bank][sub_idx]

            if self.piped and self.pool is not None:
                def _finish(event=ev, pinned_buf=buf, out_f=output_frame):
                    event.synchronize()
                    unpack_fn(pinned_buf, out_f)
                    return out_f

                future = self.pool.submit(_finish)
                self._bank_pending[bank] = [
                    ft
                    for ft in self._bank_pending[bank]
                    if not (ft.done() and not ft.cancelled() and ft.exception() is None)
                ]
                self._bank_pending[bank].append(future)
                return future

            ev.synchronize()
            unpack_fn(buf, output_frame)
            return output_frame

    # ------------------------------------------------------------------
    # Direct API for verification & unit tests (Astra P1 #1/#2/#3)
    # ------------------------------------------------------------------
    def infer_direct(
        self,
        left_slot: int,
        right_slot: int,
        out: torch.Tensor,
        t: float = 0.5,
        *,
        use_graph: bool = True,
        prepare_slots: bool = True,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        """Synthesize `(left_slot, right_slot)` at timestep `t` directly into validated `out`."""
        if left_slot not in (0, 1) or right_slot not in (0, 1) or left_slot == right_slot:
            raise ValueError(f"Expected distinct slots in {{0, 1}}, got ({left_slot}, {right_slot})")
        is_pinned, _ = self.validate_output_buffer(out)
        t_val = float(t)
        if not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0:
            raise ValueError(f"Expected finite timestep t in [0, 1], got {t!r}")

        with self._submit_lock:
            self._prune_inflight()
            eff_graph = bool(use_graph and self.use_cuda_graph)
            if eff_graph and not self.ready:
                if self.overlap_io:
                    self.upload_stream.synchronize()
                self._capture()
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                bridged = self._bridge_enter(stream)
                pinned_owners: tuple[object, ...] = ()
                if out.is_cuda:
                    out.record_stream(self.stream)
                    if bridged and stream is not None:
                        out.record_stream(stream)
                elif is_pinned:
                    pinned_owners = (out,)

                if eff_graph and self.ready:
                    if prepare_slots:
                        if self.inputs is not None:
                            for s in (left_slot, right_slot):
                                self.stream.wait_event(self.dev_upload_events[s])
                                self.prepare[s].replay()
                                self.consumed_events[s].record(self.stream)
                        elif len(self.staging) == 2:
                            # Non-overlapped 2-slot layout: reset prepares staging[0]->ep[0],
                            # prepare[1] prepares staging[1]->ep[1].
                            self.reset.replay()
                            self.prepare[1].replay()
                        else:
                            self.prepare[left_slot].replay()
                            self.prepare[right_slot].replay()
                        self.slot_frame_idx = [-1, -1]
                    self.shared[left_slot].replay()
                    a_ep = self.endpoints[left_slot]
                    b_ep = self.endpoints[right_slot]
                    sh = self._shared_outputs[left_slot]
                else:
                    dev_in = getattr(self, "device_input", None)
                    if self.inputs is None and dev_in is None:
                        dev_in = torch.zeros_like(self.staging[0], device=self.device)
                        self.device_input = dev_in
                    if self.inputs is not None:
                        self.stream.wait_event(self.dev_upload_events[left_slot])
                        a_ep = self._prepare_slot(dev_in, self.input_slot(left_slot))
                        self.consumed_events[left_slot].record(self.stream)
                        self.stream.wait_event(self.dev_upload_events[right_slot])
                        b_ep = self._prepare_slot(dev_in, self.input_slot(right_slot))
                        self.consumed_events[right_slot].record(self.stream)
                    else:
                        l_idx = left_slot if len(self.staging) == 2 else self.input_slot(left_slot)
                        r_idx = right_slot if len(self.staging) == 2 else self.input_slot(right_slot)
                        a_ep = self._prepare_slot(dev_in, l_idx)
                        b_ep = self._prepare_slot(dev_in, r_idx)
                    sh = self.model.run_shared(a_ep, b_ep)
                self._run_synth_body(a_ep, b_ep, sh, out, t_val, None)
                self._bridge_exit(
                    stream, bridged, pinned_owners=pinned_owners, record_event=True
                )
        return out

    # ------------------------------------------------------------------
    # Legacy 2x backward-compatible methods (Mode 1)
    # ------------------------------------------------------------------
    def input_slot(self, endpoint: int) -> int:
        return 1 + endpoint if len(self.staging) == 3 else 1

    def next_input_slot(self, reset: bool = False) -> int:
        return self.input_slot(1 if reset else 1 - self.left)

    def advance_endpoint(self) -> None:
        """Prepare the staged right endpoint on the playback stream and retain it as left."""
        with self._submit_lock:
            right = 1 - self.left
            slot = self.input_slot(right)
            dev_slot = self._dev_slot_for(slot)
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                if self.inputs is not None:
                    self.stream.wait_event(self.dev_upload_events[dev_slot])
                if self.use_cuda_graph:
                    self.prepare[right].replay()
                else:
                    if not self.ready:
                        self._capture()
                    with torch.no_grad():
                        self.endpoints[right] = self._prepare_slot(
                            getattr(self, "device_input", None), slot
                        )
                if self.inputs is not None:
                    self.consumed_events[dev_slot].record(self.stream)
            self.left = right

    def submit(self, first, *, t: float = 0.5, stream: Optional[torch.cuda.Stream] = None) -> None:
        """Legacy 2x submit into `self.results[left]` (uses `shared[left]` + `synth[left][0]`)."""
        with self._submit_lock:
            self._prune_inflight()
            if not self.ready and self.fallback is None:
                try:
                    self._capture()
                except RuntimeError as exc:
                    self._handle_capture_failure(exc)
            if first is not None:
                self.left = 0
            right = 1 - self.left
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                bridged = self._bridge_enter(stream)
                if self.fallback is not None:
                    output = self.fallback(first, self.staging[self.input_slot(right)], t=t)
                    self.results[self.left].copy_(output, non_blocking=True)
                    self.left = right
                    self._bridge_exit(stream, bridged, record_event=True)
                    return
                if first is not None:
                    if self.inputs is not None:
                        self.stream.wait_event(self.dev_upload_events[0])
                    if self.use_cuda_graph:
                        self.reset.replay()
                    else:
                        with torch.no_grad():
                            self.endpoints[0] = self._prepare_slot(
                                getattr(self, "device_input", None), 0
                            )
                    if self.inputs is not None:
                        self.consumed_events[0].record(self.stream)
                left = self.left
                self.advance_endpoint()
                if self.use_cuda_graph:
                    self.shared[left].replay()
                    self._update_dt_and_replay_synth(left, 0, t)
                else:
                    with torch.no_grad():
                        a_ep = self.endpoints[left]
                        b_ep = self.endpoints[1 - left]
                        sh = (
                            self.model.run_shared(a_ep, b_ep)
                            if hasattr(self.model, "run_shared")
                            else None
                        )
                        self._run_synth_body(
                            a_ep,
                            b_ep,
                            sh,
                            self.batch_results[left][0],
                            float(t),
                            None,
                        )
                    self.synth_events[left][0].record(self.stream)
                self._bridge_exit(stream, bridged, record_event=True)
