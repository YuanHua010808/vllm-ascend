# SPDX-License-Identifier: Apache-2.0
"""Private TP control group and eager HCCL initialization for KV broadcast.

Initialize on the worker thread that constructs KVCacheStoreRecvingThread,
before Thread.start(), not inside the first request. Raw pointers remain local.
Only enable this for KV groups with byte-identical contents on every TP rank.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from bisect import bisect_left
from datetime import timedelta
import hashlib
import json
import os
import threading
import time

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    aclrtStream_t, buffer_type, hcclDataTypeEnum,
)

DEFAULT_SHARD_BYTES = 8 * 1024 * 1024
DEFAULT_PACK_BYTES = 32 * 1024 * 1024
FIX_VERSION = "TP_KV_BROADCAST_FIX_V4_2_PACKED"


def scatter_waves(entries):
    """Consecutive waves of non-overlapping destinations, preserving write order.

    Each entry is (local_address, packed_offset, nbytes). A different rank may
    have a different address layout and wave count; collective chunk sizes are
    independent of these local boundaries. Adjacent intervals do not overlap.
    """
    waves, occupied = [], []
    first = 0
    for i, (address, _, size) in enumerate(entries):
        end = address + size
        pos = bisect_left(occupied, (address,))
        overlaps = ((pos > 0 and occupied[pos - 1][1] > address)
                    or (pos < len(occupied) and occupied[pos][0] < end))
        if overlaps:
            waves.append((first, i))
            first, occupied, pos = i, [], 0
        occupied.insert(pos, (address, end))
    if entries:
        waves.append((first, len(entries)))
    return waves


def _ordered_disjoint(entries):
    # All spans were validated by the planner. Touching half-open intervals are disjoint.
    previous_end = 0
    for address, _, size in entries:
        if address < previous_end:
            return False
        previous_end = address + size
    return True


def build_pack_plan(addrs, sizes, capacity):
    """Split a logical byte stream into bounded, reusable HBM staging chunks.

    This function touches metadata only. Raw KV addresses stay local. No
    contiguous allocation or common numerical address is assumed for KV.
    """
    return _build_pack_plan(list(map(int, addrs)), list(map(int, sizes)), capacity,
                            need_scatter=True, timings=None)


def _build_pack_plan(addrs, sizes, capacity, *, need_scatter, timings):
    if capacity <= 0 or len(addrs) != len(sizes):
        raise ValueError("invalid pack capacity or address/size lengths")
    chunks, entries, used = [], [], 0
    fast_chunks = 0
    wave_ns = 0

    def finish_chunk():
        nonlocal wave_ns, fast_chunks
        waves = []
        if need_scatter:
            if timings is not None:
                start = time.perf_counter_ns()
            if _ordered_disjoint(entries):
                waves = [(0, len(entries))]
                fast_chunks += 1
            else:
                waves = scatter_waves(entries)
            if timings is not None:
                wave_ns += time.perf_counter_ns() - start
        chunks.append({"bytes": used, "entries": entries, "waves": waves})

    for address, size in zip(addrs, sizes):
        if address <= 0 or size <= 0 or address + size > (1 << 63) - 1:
            raise ValueError("invalid KV address/size for int64 descriptors")
        while size:
            amount = min(size, capacity - used, 65536)
            # Merging local adjacent spans changes only the copy descriptors,
            # never the packed byte stream or HCCL collective boundaries.
            if (entries and entries[-1][0] + entries[-1][2] == address
                    and entries[-1][2] + amount <= 65536):
                old_addr, old_offset, old_size = entries[-1]
                entries[-1] = (old_addr, old_offset, old_size + amount)
            else:
                entries.append((address, used, amount))
            address, size, used = address + amount, size - amount, used + amount
            if used == capacity:
                finish_chunk()
                entries, used = [], 0
    if entries:
        finish_chunk()
    if timings is not None:
        timings["scatter_waves_ms"] = wave_ns / 1e6
        timings["scatter_fast_chunks"] = fast_chunks
        timings["scatter_general_chunks"] = len(chunks) - fast_chunks if need_scatter else 0
    return chunks


class _AllGroups:
    def __contains__(self, item: object) -> bool:
        return True

    def __repr__(self) -> str:
        return "<all kv_cache groups>"


ALL_GROUPS = _AllGroups()


def parse_broadcast_group_ids(raw: str | None):
    if not raw or not raw.strip():
        return frozenset()
    if raw.strip().lower() == "all":
        return ALL_GROUPS
    try:
        result = frozenset(int(v.strip()) for v in raw.split(",") if v.strip())
        if any(v < 0 for v in result):
            raise ValueError("negative group")
        return result
    except ValueError:
        logger.warning("[KVPool][TPBroadcastV2] Invalid groups=%r; disabled", raw)
        return frozenset()


class TpKvBroadcaster:
    def __init__(self, tp_rank: int, tp_size: int, shard_bytes: int = DEFAULT_SHARD_BYTES):
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.shard_bytes = int(shard_bytes)
        self._comm = None
        self._stream = None
        self._status_buf = None
        self._control = None
        self._ready = False
        self._sequence = 0
        self.root_rank = None
        self.last_prepare = {}
        self.last_broadcast = {}
        self.last_flatten_ms = 0.0
        self.last_layout = {}
        self.group_ranks = []
        self.profile = os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_PROFILE", "0") == "1"
        self._events = None
        self.mode = os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_MODE", "packed")
        self.pack_bytes = int(os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_PACK_BYTES", str(DEFAULT_PACK_BYTES)))
        self._stage = None
        self._copy_kernel = None
        self._packed_request = None
        self._phase_events = []
        self._device = torch.npu.current_device()
        self._strict = os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_STRICT", "1") != "0"
        if self.tp_size <= 1:
            return
        # The enclosing recv-thread object is constructed by the worker before
        # it starts the background Python thread. Do not move this to GET.
        self._initialize()

    @property
    def enabled(self) -> bool:
        return self._ready

    def _gather(self, obj):
        out = [None] * self.tp_size
        dist.all_gather_object(out, obj, group=self._control)
        return out

    def _initialize(self) -> None:
        tp = get_tp_group()
        ranks = list(dist.get_process_group_ranks(tp.cpu_group))
        self.group_ranks = ranks
        timeout = int(os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT", "120"))
        logger.info(
            "[KVPool][TPBroadcastV2] init_begin version=%s pid=%d thread=%s "
            "device=%s tp_rank=%d tp_size=%d ranks=%s",
            FIX_VERSION, os.getpid(), threading.current_thread().name,
            self._device, self.tp_rank, self.tp_size, ranks,
        )
        # DP replicas have disjoint TP rank sets. Only members create this Gloo
        # group; local synchronization avoids requiring unrelated DP replicas.
        # Creation failure is fatal: no control plane exists to agree fallback.
        self._control = dist.new_group(
            ranks=ranks, backend="gloo", timeout=timedelta(seconds=timeout),
            use_local_synchronization=True,
        )
        preflight_error = None
        try:
            if len(ranks) != self.tp_size:
                raise RuntimeError(f"TP size mismatch: {ranks} vs {self.tp_size}")
            if dist.get_rank(self._control) != self.tp_rank:
                raise RuntimeError("TP rank differs from private control-group rank")
            if self.shard_bytes <= 0:
                raise ValueError("shard_bytes must be positive")
            if self.mode not in ("packed", "direct", "adxl_read") or self.pack_bytes <= 0:
                raise ValueError("MODE must be packed/direct/adxl_read; PACK_BYTES must be positive")
            self.root_rank = int(os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_ROOT_RANK", "0"))
            if not 0 <= self.root_rank < self.tp_size:
                raise ValueError("ROOT_RANK out of range")
            with torch.npu.device(self._device):
                self._stream = torch.npu.Stream(device=self._device)
                with torch.npu.stream(self._stream):
                    self._status_buf = torch.zeros(1, dtype=torch.uint8, device=f"npu:{self._device}")
                self._stream.synchronize()
                if self.mode == "packed":
                    self._initialize_packing()
        except Exception as exc:
            preflight_error = f"{type(exc).__name__}: {exc}"
        prepared = self._gather({
            "error": preflight_error, "shard_bytes": self.shard_bytes,
            "strict": self._strict, "root_rank": self.root_rank,
            "mode": self.mode, "pack_bytes": self.pack_bytes,
        })
        # A mixed STRICT configuration must never make only some ranks fall back.
        strict_values = {v["strict"] for v in prepared}
        self._strict = any(strict_values)
        errors = [v["error"] for v in prepared if v["error"]]
        if len(strict_values) != 1:
            errors.append("STRICT differs between TP ranks")
        if len({v["shard_bytes"] for v in prepared}) != 1:
            errors.append("SHARD_BYTES differs between TP ranks")
        if len({v["root_rank"] for v in prepared}) != 1:
            errors.append("ROOT_RANK differs between TP ranks")
        if len({(v["mode"], v["pack_bytes"]) for v in prepared}) != 1:
            errors.append("MODE/PACK_BYTES differs between TP ranks")
        if any(v["mode"] == "adxl_read" for v in prepared):
            if errors:
                raise RuntimeError(f"ADXL preflight: {errors}")
            self._ready = True
            return
        if errors:
            self._initialization_failed("preflight", errors)
            return

        logger.info("[KVPool][TPBroadcastV2] init_hccl device=%s tp_rank=%d", self._device, self.tp_rank)
        error = None
        try:
            with torch.npu.device(self._device):
                self._comm = PyHcclCommunicator(self._control, device=self._device)
                if not self._comm.available or self._comm.disabled:
                    raise RuntimeError("PyHcclCommunicator unavailable/disabled")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("[KVPool][TPBroadcastV2] HCCL init failed device=%s tp_rank=%d", self._device, self.tp_rank)
        # This agreement is possible only after native initialization returns.
        # A hung native HCCL init cannot be canceled safely from Python.
        outcomes = self._gather({"error": error, "device": self._device})
        errors = [v["error"] for v in outcomes if v["error"]]
        if errors:
            self._initialization_failed("hccl", outcomes)
            return
        self._ready = True
        # Two events per request, not per KV span. Warm up outside requests.
        # The existing broadcast stream synchronize remains the only request
        # completion fence; no extra barrier/device-wide sync is introduced.
        if self.profile and os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_PROFILE_EVENTS", "1") == "1":
            try:
                with torch.npu.device(self._device), torch.npu.stream(self._stream):
                    start = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    start.record(self._stream)
                    end.record(self._stream)
                self._stream.synchronize()
                start.elapsed_time(end)
                self._events = (start, end)
            except Exception as exc:
                logger.warning("[KVPool][TPBroadcastProfile] event_timing_unavailable=%s; host timers remain enabled", exc)
        logger.info(
            "[KVPool][TPBroadcastV2] ready version=%s tp_rank=%d device=%s ranks=%s shard_bytes=%d mode=%s pack_bytes=%d",
            FIX_VERSION, self.tp_rank, self._device, ranks, self.shard_bytes, self.mode, self.pack_bytes,
        )

    def _initialize_packing(self):
        # Reuse the Triton-Ascend kernel already present in vllm-ascend 50e0ce608.
        # One launch handles a pointer table, rather than one Python copy/span.
        from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel
        self._copy_kernel = batch_memcpy_kernel
        with torch.npu.stream(self._stream):
            self._stage = torch.empty(self.pack_bytes, dtype=torch.uint8, device=f"npu:{self._device}")
            src = torch.arange(256, dtype=torch.int32, device=f"npu:{self._device}").to(torch.uint8)
            dst = torch.zeros_like(src)
            table = torch.tensor([[src.data_ptr(), self._stage.data_ptr()] + [0] * 30,
                                  [self._stage.data_ptr(), dst.data_ptr()] + [0] * 30,
                                  [256, 256] + [0] * 30],
                                 dtype=torch.int64, device=f"npu:{self._device}")
            for i in range(2):
                self._copy_kernel[(1,)](table[0, i:i+1], table[1, i:i+1], table[2, i:i+1], BLOCK_SIZE=4096)
        self._stream.synchronize()
        if not torch.equal(src.cpu(), dst.cpu()):
            raise RuntimeError("packed KV copy warmup failed byte validation")

    def _prepare_packed(self, addrs, sizes, *, src):
        begin = time.perf_counter_ns()
        if self._packed_request is not None:
            # The preceding root GET may have failed before any data transfer.
            # Keep its pinned metadata alive until its async upload is done.
            self._stream.synchronize()
            self._packed_request = None
        timings = {} if self.profile else None
        build_begin = time.perf_counter_ns()
        chunks = _build_pack_plan(addrs, sizes, self.pack_bytes,
                                  need_scatter=self.tp_rank != src, timings=timings)
        build_end = time.perf_counter_ns()
        stage_base = self._stage.data_ptr()
        desc = [[], [], []]
        offset = 0
        for chunk in chunks:
            chunk["first"] = offset
            for address, packed_offset, size in chunk["entries"]:
                desc[0].append(address)
                desc[1].append(stage_base + packed_offset)
                desc[2].append(size)
                offset += 1
        # Keep row starts equally aligned, limiting Triton pointer-alignment
        # specializations. Padding is never included in a launched descriptor.
        padding = (-offset) % 32
        for row in desc:
            row.extend([0] * padding)
        plan_end = time.perf_counter_ns()
        # Retain pinned CPU metadata and the NPU table through the completion
        # fence. Only this small pointer table crosses Host->NPU, not KV data.
        with torch.npu.device(self._device), torch.npu.stream(self._stream):
            host = torch.tensor(desc, dtype=torch.int64, pin_memory=True)
            table = host.to(device=f"npu:{self._device}", non_blocking=True)
        metadata_end = time.perf_counter_ns()
        if self._events:
            needed = 2 * len(chunks)  # pack+broadcast on root; broadcast+scatter elsewhere
            with torch.npu.device(self._device), torch.npu.stream(self._stream):
                previous = len(self._phase_events)
                while len(self._phase_events) < needed:
                    pair = (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                    pair[0].record(self._stream)
                    pair[1].record(self._stream)
                    self._phase_events.append(pair)
            if len(self._phase_events) != previous:
                # Event resource creation/first recording is outside GET and
                # outside the measured data pipeline, but included in total.
                self._stream.synchronize()
                for start, end in self._phase_events[previous:]:
                    start.elapsed_time(end)
        self._packed_request = dict(chunks=chunks, host=host, table=table)
        if timings is not None:
            timings["build_pack_plan_ms"] = (build_end - build_begin) / 1e6
            timings["desc_fill_ms"] = (plan_end - build_end) / 1e6
        return dict(**(timings or {}), pack_plan_ms=(plan_end - begin) / 1e6,
                    metadata_enqueue_ms=(metadata_end - plan_end) / 1e6,
                    phase_event_setup_ms=(time.perf_counter_ns() - metadata_end) / 1e6)

    def _initialization_failed(self, phase, details):
        self._ready = False
        message = f"[KVPool][TPBroadcastV2] init_failed phase={phase} all_rank_details={details}"
        if self._strict:
            raise RuntimeError(message + "; strict=1: stop startup, do not benchmark fallback")
        logger.warning("%s; all TP ranks use per-rank remote GET", message)

    def prepare_request(self, request_id, keys, addrs, sizes, block_ids, src=0) -> bool:
        """Agree request identity/order/shape before a root issues remote GET."""
        begin = time.perf_counter_ns()
        self.last_prepare = {}
        self.last_broadcast = {}
        self.last_flatten_ms = 0.0
        self.last_layout = {}
        if not self._ready:
            return False
        error = None
        packing_metrics = {}
        try:
            if not 0 <= src < self.tp_size:
                raise ValueError("root rank out of range")
            if not (len(keys) == len(addrs) == len(sizes) == len(block_ids)):
                raise ValueError("outer key/address/size/block-id lengths differ")
            packed = self.mode == "packed"
            size_rows = []
            if packed:
                flat_addrs = []
                flat_sizes = []
            for aa, ss in zip(addrs, sizes):
                if len(aa) != len(ss):
                    raise ValueError("inner address/size lengths differ")
                row_sizes = list(map(int, ss))
                size_rows.append(row_sizes)
                if packed:
                    # The planner validates these normalized spans before agreement.
                    flat_addrs.extend(map(int, aa))
                    flat_sizes.extend(row_sizes)
                elif any(int(a) <= 0 or s <= 0 for a, s in zip(aa, row_sizes)):
                    raise ValueError("invalid address or size")
            shape = json.dumps(
                [str(request_id), src, list(keys), size_rows, [int(b) for b in block_ids]],
                ensure_ascii=True, separators=(",", ":"),
            )
            digest = hashlib.sha256(shape.encode()).hexdigest()
            if packed:
                packing_metrics = self._prepare_packed(flat_addrs, flat_sizes, src=src)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            digest = None
        gather_begin = time.perf_counter_ns()
        rows = self._gather({"sequence": self._sequence, "digest": digest, "error": error})
        gather_end = time.perf_counter_ns()
        self.last_prepare = {
            "plan_local_ms": (gather_begin - begin) / 1e6,
            "plan_agree_ms": (gather_end - gather_begin) / 1e6,
            **packing_metrics,
        }
        self._sequence += 1
        if (any(v["error"] for v in rows) or len({v["sequence"] for v in rows}) != 1
                or len({v["digest"] for v in rows}) != 1):
            raise RuntimeError(f"TP broadcast request/shape mismatch before GET: {rows}")
        return True

    def broadcast_result(self, ret, count: int, src: int = 0) -> list[int]:
        """Publish identical per-key GET results on a separate CPU group.

        No GPU status write is needed on the hot path, eliminating the old
        default-stream fill / dedicated-stream broadcast race altogether.
        """
        if self.tp_rank == src:
            try:
                payload = [int(v) for v in ret] if ret is not None else [1] * count
                if len(payload) != count:
                    raise ValueError("GET result length mismatch")
            except Exception:
                payload = [1] * count
        else:
            payload = None
        objects = [payload]
        ranks = dist.get_process_group_ranks(self._control)
        dist.broadcast_object_list(objects, src=ranks[src], group=self._control)
        return objects[0]

    def _iter_shards(self, addrs: Sequence[int], sizes: Sequence[int]) -> Iterable[tuple[int, int]]:
        if len(addrs) != len(sizes):
            raise ValueError("address/size lengths differ")
        for addr, size in zip(addrs, sizes):
            if int(addr) <= 0 or int(size) <= 0:
                raise ValueError("invalid broadcast address/size")
            for offset in range(0, int(size), self.shard_bytes):
                yield int(addr) + offset, min(self.shard_bytes, int(size) - offset)

    def broadcast_entries(self, addr_list, size_list, src=0) -> bool:
        if self.mode == "packed":
            return self._broadcast_packed(addr_list, size_list, src)
        return self._broadcast_direct_entries(addr_list, size_list, src)

    def _broadcast_direct_entries(self, addr_list, size_list, src=0) -> bool:
        if not self._ready:
            return False
        begin = time.perf_counter_ns()
        calls = 0
        with torch.npu.device(self._device):
            with torch.npu.stream(self._stream):
                if self._events:
                    self._events[0].record(self._stream)
                enqueue_begin = time.perf_counter_ns()
                for addr, size in self._iter_shards(addr_list, size_list):
                    self._comm.hccl.hcclBroadcast(
                        buffer_type(addr), size, hcclDataTypeEnum.hcclUint8, src,
                        self._comm.comm, aclrtStream_t(self._stream.npu_stream),
                    )
                    calls += 1
                enqueue_end = time.perf_counter_ns()
                if self._events:
                    self._events[1].record(self._stream)
            sync_begin = time.perf_counter_ns()
            self._stream.synchronize()
            sync_end = time.perf_counter_ns()
        device_ms = None
        if self._events:
            try:
                device_ms = float(self._events[0].elapsed_time(self._events[1]))
            except Exception:
                logger.exception("[KVPool][TPBroadcastProfile] elapsed_time unavailable")
        self.last_broadcast = {
            "mode": "direct",
            "entries": len(size_list), "hccl_calls": calls,
            "enqueue_ms": (enqueue_end - enqueue_begin) / 1e6,
            "tail_wait_ms": (sync_end - sync_begin) / 1e6,
            "event_and_context_ms": ((enqueue_begin - begin) + (sync_begin - enqueue_end)) / 1e6,
            "hccl_wall_ms": (sync_end - begin) / 1e6,
            "device_stream_span_ms": device_ms,
        }
        return True

    def _broadcast_packed(self, addr_list, size_list, src=0) -> bool:
        if not self._ready:
            return False
        prepared = self._packed_request
        if prepared is None:
            raise RuntimeError("packed transfer requires prepare_request before GET")
        begin = time.perf_counter_ns()
        chunks, table = prepared["chunks"], prepared["table"]
        counters = dict(pack_kernel_calls=0, scatter_kernel_calls=0, hccl_calls=0)
        host_ms = dict(pack_enqueue_ms=0.0, broadcast_enqueue_ms=0.0, scatter_enqueue_ms=0.0)
        phase_samples = []

        def phase(name, call):
            pair = self._phase_events[len(phase_samples)] if self._events else None
            if pair:
                pair[0].record(self._stream)
            t = time.perf_counter_ns()
            call()
            host_ms[name + "_enqueue_ms"] += (time.perf_counter_ns() - t) / 1e6
            if pair:
                pair[1].record(self._stream)
            phase_samples.append((name, pair))

        def copy_range(first, end, reverse=False):
            if first == end:
                return
            addresses = table[0, first:end]
            staging = table[1, first:end]
            lengths = table[2, first:end]
            self._copy_kernel[(end - first,)](
                staging if reverse else addresses,
                addresses if reverse else staging, lengths, BLOCK_SIZE=4096,
            )

        def broadcast_chunk(size):
            for offset in range(0, size, self.shard_bytes):
                self._comm.hccl.hcclBroadcast(
                    buffer_type(self._stage.data_ptr() + offset), min(self.shard_bytes, size - offset),
                    hcclDataTypeEnum.hcclUint8, src, self._comm.comm,
                    aclrtStream_t(self._stream.npu_stream),
                )
                counters["hccl_calls"] += 1

        def scatter_chunk(chunk):
            for first, end in chunk["waves"]:
                copy_range(chunk["first"] + first, chunk["first"] + end, reverse=True)
                counters["scatter_kernel_calls"] += 1

        # All table views are made on this stream; the table, original KV cache
        # and reusable staging buffer stay alive until the final stream fence.
        # A receiver scatters a chunk before its staging buffer is overwritten.
        with torch.npu.device(self._device), torch.npu.stream(self._stream):
            if self._events:
                self._events[0].record(self._stream)
            enqueue_begin = time.perf_counter_ns()
            for chunk in chunks:
                if self.tp_rank == src:
                    phase("pack", lambda c=chunk: copy_range(c["first"], c["first"] + len(c["entries"])))
                    counters["pack_kernel_calls"] += 1
                phase("broadcast", lambda c=chunk: broadcast_chunk(c["bytes"]))
                if self.tp_rank != src:
                    phase("scatter", lambda c=chunk: scatter_chunk(c))
            enqueue_end = time.perf_counter_ns()
            if self._events:
                self._events[1].record(self._stream)
        sync_begin = time.perf_counter_ns()
        self._stream.synchronize()
        sync_end = time.perf_counter_ns()
        device_ms = None
        phase_ms = {name + "_device_ms": None for name in ("pack", "broadcast", "scatter")}
        event_error = None
        if self._events:
            try:
                device_ms = float(self._events[0].elapsed_time(self._events[1]))
                for name in ("pack", "broadcast", "scatter"):
                    phase_ms[name + "_device_ms"] = sum(
                        float(pair[0].elapsed_time(pair[1])) for label, pair in phase_samples if label == name
                    )
            except Exception as exc:
                phase_ms = {k: None for k in phase_ms}
                event_error = str(exc)
                logger.exception("[KVPool][TPBroadcastProfile] packed phase timing unavailable")
        self.last_broadcast = dict(
            mode="packed", entries=len(size_list), pack_chunks=len(chunks),
            descriptor_entries=sum(len(c["entries"]) for c in chunks),
            pack_capacity_bytes=self.pack_bytes, packed_payload_bytes=sum(size_list),
            enqueue_ms=(enqueue_end - enqueue_begin) / 1e6,
            tail_wait_ms=(sync_end - sync_begin) / 1e6,
            event_and_context_ms=((enqueue_begin - begin) + (sync_begin - enqueue_end)) / 1e6,
            pipeline_wall_ms=(sync_end - begin) / 1e6,
            device_stream_span_ms=device_ms,
            phase_event_pairs=len(phase_samples) if self._events else 0,
            phase_event_error=event_error, **host_ms, **phase_ms, **counters,
        )
        self._packed_request = None  # Completion fence above makes table release safe.
        return True

    def broadcast_nested(self, addr_list, size_list, src=0) -> bool:
        if self.mode == "adxl_read":
            return self.adxl.finish()
        begin = time.perf_counter_ns()
        addrs = [a for row in addr_list for a in row]
        sizes = [s for row in size_list for s in row]
        if self.profile:
            runs = sum(i == 0 or addrs[i - 1] + sizes[i - 1] != addr for i, addr in enumerate(addrs))
            self.last_layout = {
                "local_contiguous_runs": runs,
                "span_sizes_top8": dict(Counter(sizes).most_common(8)),
            }
        self.last_flatten_ms = (time.perf_counter_ns() - begin) / 1e6
        return self.broadcast_entries(addrs, sizes, src)

    def broadcast_status(self, ok: bool, src=0) -> bool:
        """Compatibility API: fill and HCCL broadcast use the SAME stream."""
        if not self._ready:
            raise RuntimeError("broadcast_status called on unavailable communicator")
        with torch.npu.device(self._device):
            with torch.npu.stream(self._stream):
                if self.tp_rank == src:
                    self._status_buf.fill_(int(ok))
                self._comm.hccl.hcclBroadcast(
                    buffer_type(self._status_buf.data_ptr()), 1, hcclDataTypeEnum.hcclUint8,
                    src, self._comm.comm, aclrtStream_t(self._stream.npu_stream),
                )
            self._stream.synchronize()
            return bool(self._status_buf.item())
