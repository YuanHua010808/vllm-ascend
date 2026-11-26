"""Single-host TP fan-out with a bounded producer/consumer window.

A private loopback TCPStore carries only short status messages. KV bytes
are always read through the registered native ADXL buffers.
"""
from bisect import bisect_left
from datetime import timedelta
from itertools import chain
import json
import logging
import os
from time import perf_counter_ns as now

log = logging.getLogger(__name__)
READY, FAILED = b"1", b"0"

def split_ends(sizes, safe, weights):
    n = len(sizes)
    if len(weights) == 1:
        return [n]
    total = sum(map(sum, sizes))
    boundaries = []
    for cut, prefix in safe:
        if not boundaries or prefix != boundaries[-1][1]:
            boundaries.append((cut, prefix))
    if len(boundaries) < len(weights):
        return [k for k, _ in boundaries] + [n]
    scale = sum(weights)
    scaled = [v * scale for _, v in boundaries]
    result = []
    start = target = 0
    for i, weight in enumerate(weights[:-1]):
        target += total * weight
        # Keep enough distinct safe cuts for the following chunks.
        last = len(boundaries) - (len(weights) - 1 - i)
        j = bisect_left(scaled, target, start, last + 1)
        options = (max(start,j-1), min(j,last))
        best = min(options, key=lambda x: (abs(scaled[x]-target), x))
        result.append(boundaries[best][0])
        start = best + 1
    return result + [n]

def byte_ends(sizes, safe, capacity):
    """Group consecutive indivisible spans, limiting payload bytes per GET."""
    n = len(sizes)
    total = sum(map(sum, sizes))
    if total <= capacity:
        return [n]
    ends = []
    start_bytes = previous_bytes = previous_key = 0
    for key, prefix in chain(safe, [(n, total)]):
        if prefix == previous_bytes:
            continue
        # Flush the pending keys before the next indivisible span overflows.
        if prefix - start_bytes > capacity and previous_bytes > start_bytes:
            ends.append(previous_key)
            start_bytes = previous_bytes
        # An indivisible span larger than capacity runs alone.
        if prefix - start_bytes >= capacity:
            ends.append(key)
            start_bytes = prefix
        previous_key, previous_bytes = key, prefix
    if not ends or ends[-1] != n:
        ends.append(n)
    return ends

def open_store(b):
    import torch.distributed as dist
    timeout = timedelta(seconds=int(os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT","120")))
    def open_one(port, master):
        return dist.TCPStore("127.0.0.1",port,b.tp_size,master,timeout,wait_for_workers=False)
    root = b.tp_rank == b.root_rank
    port = error = None
    if root:
        try:
            store = open_one(0, True)
            port = store.port
        except Exception as exc:
            error = repr(exc)
    rows = b._gather((port,error))
    port,error = rows[b.root_rank]
    if error: raise RuntimeError(f"ADXL control listener: {error}")
    if not root:
        try:
            store = open_one(port, False)
        except Exception as exc:
            error = repr(exc)
    errors = b._gather(error)
    if any(errors): raise RuntimeError(f"ADXL control connection: {errors}")
    return store

def get_ok(store, keys, addresses, sizes, lo, hi):
    try:
        result = store.get(keys[lo:hi], addresses[lo:hi], sizes[lo:hi])
        return result is not None and len(result) == hi-lo and all(int(v)==0 for v in result)
    except Exception:
        log.exception("ADXL root GET failed for keys [%d, %d)", lo, hi)
        return False

class Window:
    def __init__(self, store, weights, depth, chunk_bytes=None):
        self.store = store
        self.weights = weights
        self.depth = depth
        self.chunk_bytes = chunk_bytes

    @classmethod
    def open(cls, broadcaster, raw):
        cfg = json.loads(raw)
        weights = cfg.get("weights")
        capacity = cfg.get("chunk_bytes")
        depth = cfg["depth"]
        if type(depth) is not int or depth < 1:
            raise ValueError("positive window depth required")
        if (weights is None) == (capacity is None):
            raise ValueError("select either weights or chunk_bytes")
        if capacity is not None and (type(capacity) is not int or capacity < 1):
            raise ValueError("chunk_bytes must be a positive integer")
        if weights is not None and (not isinstance(weights, list) or not weights
                                    or any(type(w) is not int or w <= 0 for w in weights)):
            raise ValueError("positive integer weights required")
        return cls(open_store(broadcaster), weights, depth, capacity)

    def execute(self, owner, keys, addresses, sizes, metrics):
        fan = owner._tp_broadcaster.adxl
        b = fan.b
        root = b.tp_rank == b.root_rank
        plan, fan.plan = fan.plan, None
        batches, fan.pipeline_batches = fan.pipeline_batches, None
        n = len(batches)
        depth = min(n,self.depth)
        prefix = f"q{b._sequence}/"
        # Only chunks that can gate another GET need individual acknowledgements.
        # The final group completion covers the remaining tail of the window.
        peers = [r for r in range(b.tp_size) if r != b.root_rank]
        published = acknowledged = 0
        read_error = None
        ok = True
        get_time = read_time = credit_time = ready_time = calls = 0
        for i,(lo,hi,waves) in enumerate(batches):
            ready = f"{prefix}{i}/ready"
            if root:
                if i >= depth:
                    oldest = i-depth
                    acks = [f"{prefix}{oldest}/ack{r}" for r in peers]
                    t = now()
                    ok = all(v == READY for v in self.store.multi_get(acks))
                    credit_time += now()-t
                    acknowledged += 1
                if ok:
                    t = now()
                    ok = get_ok(owner.m_store, keys, addresses, sizes, lo, hi)
                    end = now()
                    get_time += end-t
                    metrics[f"pipe_get{i}_begin_ns"] = t
                    metrics[f"pipe_get{i}_end_ns"] = end
                if i == 0 and ok: metrics["broadcast_begin_ns"] = now()
                self.store.set(ready, READY if ok else FAILED)
                if ok: published += 1
            else:
                t = now()
                ok = self.store.get(ready) == READY
                ready_time += now()-t
                if i == 0 and ok: metrics["broadcast_begin_ns"] = now()
            if not ok: break
            if not root:
                if read_error is None:
                    t = now()
                    try:
                        fan.native.read(plan[0],plan[1],plan[2],waves)
                    except Exception as exc:
                        read_error = repr(exc)
                    end = now()
                    calls += len(waves)
                    read_time += end-t
                    metrics[f"pipe_read{i}_begin_ns"] = t
                    metrics[f"pipe_read{i}_end_ns"] = end
                if i + depth < n:
                    self.store.set(f"{prefix}{i}/ack{b.tp_rank}", FAILED if read_error else READY)
        # Every participating rank has stopped reading these source addresses.
        # Even after a failed GET, drain outstanding readers before returning.
        t = now()
        states = b._gather((ok,read_error))
        end = now()
        if root:
            # On early cancellation, some ACKs were produced but never consumed.
            # TCPStore SET and the Gloo collective use independent connections.
            # Drain unread ACKs before deletion so a delayed SET cannot re-create a key.
            ack_count = min(published, n-depth)
            pending = [f"{prefix}{k}/ack{r}" for k in range(acknowledged, ack_count)
                       for r in peers]
            if pending:
                self.store.multi_get(pending)
            for k in range(i+1):
                self.store.delete_key(f"{prefix}{k}/ready")
            for k in range(ack_count):
                for r in peers:
                    self.store.delete_key(f"{prefix}{k}/ack{r}")
        if any(err for _,err in states):
            raise RuntimeError(f"ADXL stream read failed: {states}")
        if "broadcast_begin_ns" in metrics:
            metrics["broadcast_end_ns"] = end
            metrics["broadcast_wall_ms"] = (end-metrics["broadcast_begin_ns"])/1e6
        metrics.update(pipe_batches=n, pipe_depth=self.depth, pipe_weights=self.weights,
                       pipe_chunk_bytes=self.chunk_bytes,
                       pipe_protocol="window", pipe_credit_wait_ms=credit_time/1e6,
                       pipe_ready_wait_ms=ready_time/1e6, result_wait_ms=ready_time/1e6,
                       root_get_ms=get_time/1e6 if root else None)
        b.last_broadcast.update(mode="adxl_read", hccl_calls=0, entries=len(plan[0]),
                                adxl_read_calls=calls,adxl_read_ms=read_time/1e6,
                                adxl_ack_ms=(end-t)/1e6)
        return all(succeeded for succeeded,_ in states)
