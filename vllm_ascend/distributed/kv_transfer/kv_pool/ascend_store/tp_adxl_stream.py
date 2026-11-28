"""Single-host TP fan-out with a bounded producer/consumer window.

A private loopback TCPStore carries only short status messages. KV bytes
are always read through the registered native ADXL buffers.
"""
from bisect import bisect_left
from datetime import timedelta
from itertools import chain
import json
import logging
from vllm_ascend import envs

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
    from .tp_kv_adxl import AdxlSetupError
    import torch.distributed as dist
    timeout = timedelta(seconds=int(envs.VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT))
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
    if error: raise AdxlSetupError(f"ADXL control listener: {error}")
    if not root:
        try:
            store = open_one(port, False)
        except Exception as exc:
            error = repr(exc)
    errors = b._gather(error)
    if any(errors): raise AdxlSetupError(f"ADXL control connection: {errors}")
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
        from .tp_kv_adxl import AdxlSetupError
        try:
            weights, depth, capacity = cls.parse_config(raw)
        except (ValueError, TypeError, KeyError) as exc:
            raise AdxlSetupError(f"Invalid ADXL stream configuration: {exc}") from exc
        return cls(open_store(broadcaster), weights, depth, capacity)

    @staticmethod
    def parse_config(raw):
        cfg = json.loads(raw)
        if not isinstance(cfg, dict):
            raise ValueError("expected a JSON object")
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
        return weights, depth, capacity

    def execute(self, owner, keys, addresses, sizes):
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
        ready_count = 0
        published = acknowledged = 0
        read_error = None
        ok = True
        for i,(lo,hi,waves) in enumerate(batches):
            ready = f"{prefix}{i}/ready"
            if root:
                if i >= depth:
                    oldest = i-depth
                    acks = [f"{prefix}{oldest}/ack{r}" for r in peers]
                    ok = all(v == READY for v in self.store.multi_get(acks))
                    acknowledged += 1
                if ok:
                    ok = get_ok(owner.m_store, keys, addresses, sizes, lo, hi)
                self.store.set(ready, READY if ok else FAILED)
                ready_count += 1
                if ok: published += 1
            else:
                ok = self.store.get(ready) == READY
            if not ok: break
            if not root:
                if read_error is None:
                    try:
                        fan.native.read(plan[0],plan[1],plan[2],waves)
                    except Exception as exc:
                        read_error = repr(exc)
                if i + depth < n:
                    self.store.set(f"{prefix}{i}/ack{b.tp_rank}", FAILED if read_error else READY)
        # Every participating rank has stopped reading these source addresses.
        # Even after a failed GET, drain outstanding readers before returning.
        states = b._gather((ok,read_error))
        if root:
            # On early cancellation, some ACKs were produced but never consumed.
            # TCPStore SET and the Gloo collective use independent connections.
            # Drain unread ACKs before deletion so a delayed SET cannot re-create a key.
            ack_count = min(published, n-depth)
            pending = [f"{prefix}{k}/ack{r}" for k in range(acknowledged, ack_count)
                       for r in peers]
            if pending:
                self.store.multi_get(pending)
            for k in range(ready_count):
                self.store.delete_key(f"{prefix}{k}/ready")
            for k in range(ack_count):
                for r in peers:
                    self.store.delete_key(f"{prefix}{k}/ack{r}")
        if any(err for _,err in states):
            raise RuntimeError(f"ADXL stream read failed: {states}")
        return all(succeeded for succeeded,_ in states)
