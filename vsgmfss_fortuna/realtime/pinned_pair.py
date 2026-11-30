"""Replay a native midpoint directly between the adapter's pinned host buffers."""

import warnings
import torch
from vsgmfss_fortuna.realtime.faithful import LearnedGraph


class PinnedPair:
    def __init__(self, model, decode, encode, staging, result, *, overlap_io=False, encode_pinned=None):
        self.model = model
        self.decode = decode
        self.encode = encode
        self.encode_pinned = encode_pinned if overlap_io else None
        self.staging = staging
        self.ready = False
        self.fallback = None
        self.left = 0

        self.results = [result, result]
        self.inputs = None
        self.direct_reset = overlap_io and len(staging) == 3
        if overlap_io:
            self.results[1] = torch.empty_like(result, pin_memory=True)
            device_staging = staging[1:] if self.direct_reset else staging
            self.inputs = [torch.empty_like(x, device=torch.cuda.current_device()) for x in device_staging]
            self.upload_stream = torch.cuda.Stream()
            self.upload_stream.wait_stream(torch.cuda.current_stream())
            for buf in self.inputs:
                buf.record_stream(self.upload_stream)
            self.upload_events = [torch.cuda.Event(blocking=True) for _ in staging]
            self.consumed = [torch.cuda.Event() for _ in self.inputs]
            if self.direct_reset:
                # A restart and the next even endpoint use the same prepare graph.
                # Serialize GPU reuse of that slot while retaining distinct host DMA events.
                self.inputs.insert(0, self.inputs[0])
                self.consumed.insert(0, self.consumed[0])

    def wait_host_slot(self, slot):
        self.upload_events[slot].synchronize()

    def upload(self, slot):
        # The previous prepare graph may still be reading this device slot.
        with torch.cuda.stream(self.upload_stream):
            self.upload_stream.wait_event(self.consumed[slot])
            self.inputs[slot].copy_(self.staging[slot], non_blocking=True)
            self.upload_events[slot].record(self.upload_stream)

    def _prepare_slot(self, device_input, slot):
        if self.inputs is None:
            device_input.copy_(self.staging[slot], non_blocking=True)
        else:
            device_input = self.inputs[slot]
        return self.model.prepare(self.decode(device_input))

    def _capture(self):
        stream = torch.cuda.current_stream()
        left, right = self.staging[0], self.staging[-1]
        device_input = left.to(stream.device, non_blocking=True)
        a = self.model.prepare(self.decode(device_input))
        device_input.copy_(right, non_blocking=True)
        b = self.model.prepare(self.decode(device_input))
        warm_image = self.model(a, b)
        if self.encode_pinned is not None:
            try:
                # The Triton launcher resolves both pinned allocations through the CUDA driver.
                for output in self.results:
                    self.encode_pinned(warm_image, dest=output)
            except ValueError:
                self.encode_pinned = None
        if self.encode_pinned is None:
            self.encode(warm_image)
        del warm_image
        stream.synchronize()
        del a, b
        if self.inputs is not None:
            # Overlapped I/O captures self.inputs[slot]; release warmup staging VRAM.
            del device_input
            device_input = None
        endpoints = []
        prepare = []
        for i in range(2):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream, capture_error_mode="thread_local"):
                endpoint = self._prepare_slot(device_input, self.input_slot(i))
            prepare.append(g)
            endpoints.append(endpoint)
        # Keep the source pinned tensors and active device allocations alive across replays.
        if device_input is not None:
            self.device_input = device_input
        self.endpoints = endpoints
        pool = torch.cuda.graph_pool_handle()
        if self.direct_reset:
            reset = prepare[0]
        else:
            reset = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                reset, pool=pool, stream=stream, capture_error_mode="thread_local"
            ):
                first = self._prepare_slot(device_input, 0)
                for dest, src in zip(endpoints[0], first, strict=True):
                    dest.copy_(src)
        finish = []
        for i in range(2):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g, pool=pool, stream=stream, capture_error_mode="thread_local"
            ):
                image = self.model(endpoints[i], endpoints[1 - i])
                if self.encode_pinned is None:
                    self.results[i].copy_(self.encode(image), non_blocking=True)
                else:
                    self.encode_pinned(image, dest=self.results[i])
            finish.append(g)
        self.reset, self.prepare, self.finish = reset, prepare, finish
        self.ready = True

    def input_slot(self, endpoint):
        return 1 + endpoint if len(self.staging) == 3 else 1

    def next_input_slot(self, reset=False):
        return self.input_slot(1 if reset else 1 - self.left)

    def advance_endpoint(self):
        """Prepare the staged right endpoint on the playback stream and retain it as left."""
        right = 1 - self.left
        slot = self.input_slot(right)
        if self.inputs is not None:
            torch.cuda.current_stream().wait_event(self.upload_events[slot])
        self.prepare[right].replay()
        if self.inputs is not None:
            self.consumed[slot].record()
        self.left = right

    def submit(self, first):
        if not self.ready and self.fallback is None:
            try:
                self._capture()
            except RuntimeError as exc:
                warnings.warn(
                    f"GMFSS pinned graph unavailable, using the native graph: {exc}"
                )
                self.__dict__.pop("endpoints", None)
                self.__dict__.pop("device_input", None)
                self.fallback = LearnedGraph(self.model, self.decode, self.encode)
        if first is not None:
            self.left = 0
        right = 1 - self.left
        if self.fallback is not None:
            output = self.fallback(first, self.staging[self.input_slot(right)])
            self.results[self.left].copy_(output, non_blocking=True)
            self.left = right
            return
        if first is not None:
            if self.inputs is not None:
                torch.cuda.current_stream().wait_event(self.upload_events[0])
            self.reset.replay()
            if self.inputs is not None:
                self.consumed[0].record()
        left = self.left
        self.advance_endpoint()
        self.finish[left].replay()
