"""Intra-host TP fan-out from the root's registered KV buffers."""
from array import array
import atexit
from bisect import bisect_right
import ctypes as C
import logging
import os
from pathlib import Path
import socket
import time

log = logging.getLogger(__name__)
U64 = C.c_uint64
PTR = C.POINTER(U64)


def words(data):
    return (U64 * len(data)).from_buffer(data) if data else (U64 * 0)()


class Native:
    def __init__(self, endpoint, regions):
        path = Path(os.environ["VLLM_ASCEND_KV_ADXL_LIB"]).resolve(strict=True)
        self.lib = C.CDLL(str(path))
        self.lib.kv_error.restype = C.c_char_p
        signatures = {
            "kv_open": [C.c_char_p, PTR, PTR, C.c_size_t, C.POINTER(C.c_void_p)],
            "kv_connect": [C.c_void_p, C.c_char_p, C.c_int],
            "kv_read": [C.c_void_p, PTR, PTR, PTR, C.c_size_t, C.c_size_t, C.c_int],
            "kv_close": [C.c_void_p],
        }
        for name, args in signatures.items():
            getattr(self.lib, name).argtypes = args
            getattr(self.lib, name).restype = C.c_int
        self.handle = C.c_void_p()
        starts = array("Q", (p for p, n in regions))
        lengths = array("Q", (n for p, n in regions))
        self.check(self.lib.kv_open(endpoint.encode(), words(starts), words(lengths),
                                    len(starts), C.byref(self.handle)))
        atexit.register(self.close)

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.kv_error().decode(errors="replace"))

    def close(self):
        if self.handle:
            self.check(self.lib.kv_close(self.handle))
            self.handle = C.c_void_p()

    def connect(self, peer):
        self.check(self.lib.kv_connect(self.handle, peer.encode(), 30000))

    def read(self, dst, src, sizes, waves):
        local, remote, lengths = map(words, (dst, src, sizes))
        for start, end in waves:
            self.check(self.lib.kv_read(self.handle, local, remote, lengths, start, end, 30000))


def agreed(rows, phase):
    errors = [(rank, row["error"]) for rank, row in enumerate(rows) if row.get("error")]
    if errors:
        raise RuntimeError(f"TP ADXL {phase} failed {errors}")


class Fanout:
    def __init__(self, broadcaster, regions, wave_fn):
        self.b = broadcaster
        self.waves = wave_fn
        self.plan = None
        error = None
        endpoint = boot = None
        try:
            self.regions = sorted(set((int(p), int(n)) for p, n in regions))
            self.starts = [p for p, n in self.regions]
            self.ends = [p + n for p, n in self.regions]
            if (not self.starts or any(p <= 0 or n <= 0 for p, n in self.regions)
                    or any(e > p for e, p in zip(self.ends, self.starts[1:]))):
                raise ValueError("invalid or overlapping KV registration regions")
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            ip = os.getenv("VLLM_ASCEND_KV_ADXL_IP") or os.getenv("VLLM_HOST_IP") or "127.0.0.1"
            with socket.socket() as sock:
                sock.bind((ip, 0))
                endpoint = f"{ip}:{sock.getsockname()[1]}"
            self.native = Native(endpoint, self.regions)
        except Exception as exc:
            error = repr(exc)
        self.pipeline = os.getenv("VLLM_ASCEND_KV_ADXL_PIPE2") == "1"
        stream = os.getenv("VLLM_ASCEND_KV_ADXL_STREAM", "") if self.pipeline else ""
        ratio = os.getenv("VLLM_ASCEND_KV_ADXL_FIRST_PCT", "50") if self.pipeline and not stream else "50"
        rows = self.b._gather(dict(endpoint=endpoint, host=boot, error=error,
                                   pipeline=self.pipeline, ratio=ratio, stream=stream))
        if len({r["stream"] for r in rows}) != 1:
            raise RuntimeError("ADXL stream configuration differs among ranks")
        if len({r["ratio"] for r in rows}) != 1:
            raise RuntimeError("ADXL batch ratio differs among TP ranks")
        self.first_pct = int(ratio)
        if not 0 < self.first_pct < 100:
            raise ValueError("ADXL first batch percentage must be between 1 and 99")
        if len({r["pipeline"] for r in rows}) != 1:
            raise RuntimeError("ADXL pipeline setting differs among TP ranks")
        agreed(rows, "register")
        if len({row["host"] for row in rows}) != 1 or len({row["endpoint"] for row in rows}) != len(rows):
            raise RuntimeError("ADXL requires distinct endpoints in one host TP group")
        if self.b.tp_rank != self.b.root_rank:
            try:
                self.native.connect(rows[self.b.root_rank]["endpoint"])
            except Exception as exc:
                error = repr(exc)
        agreed(self.b._gather({"error": error}), "connect")
        self.window = None
        if stream:
            from .tp_adxl_stream import Window
            self.window = Window.open(self.b, stream)
        log.info("[KVPool][TPAdxl] ready rank=%s root=%s endpoint=%s regions=%s",
                 self.b.tp_rank, self.b.root_rank, endpoint, len(self.regions))

    def prepare(self, addresses, lengths):
        begin = time.perf_counter_ns()
        root = self.b.tp_rank == self.b.root_rank
        source = error = None
        self.plan = None
        try:
            local = array("Q", (int(p) for row in addresses for p in row))
            sizes = array("Q", (int(n) for row in lengths for n in row))
            if len(local) != len(sizes):
                raise ValueError("address and length counts differ")
            for p, n in zip(local, sizes):
                i = bisect_right(self.starts, p) - 1
                if i < 0 or n == 0 or p + n > self.ends[i]:
                    raise ValueError("KV span outside registered memory")
            if root:
                source = local.tobytes()
                waves = []
            else:
                waves = destination_waves(local, sizes, self.waves)
        except Exception as exc:
            error = repr(exc)
        rows = self.b._gather(dict(error=error, source=source))
        agreed(rows, "descriptors")
        remote = array("Q")
        if not root:
            remote.frombytes(rows[self.b.root_rank]["source"])
            if len(remote) != len(local):
                raise RuntimeError("wrong root address count")
        self.plan = (local, remote, sizes, waves)
        self.b.last_prepare.update(mode="adxl_read", adxl_plan_ms=(time.perf_counter_ns() - begin) / 1e6)

    def finish(self):
        local, remote, sizes, waves = self.plan
        self.plan = None
        error = None
        begin = time.perf_counter_ns()
        try:
            if self.b.tp_rank != self.b.root_rank:
                self.native.read(local, remote, sizes, waves)
        except Exception as exc:
            error = repr(exc)
        done = time.perf_counter_ns()
        agreed(self.b._gather({"error": error}), "read completion")
        self.b.last_broadcast.update(mode="adxl_read", entries=len(local), hccl_calls=0,
                                     adxl_read_calls=len(waves),
                                     adxl_read_ms=(done - begin) / 1e6 if waves else 0.0,
                                     adxl_ack_ms=(time.perf_counter_ns() - done) / 1e6)
        return True


def destination_waves(local, sizes, split_overlaps):
    if not local:
        return []
    # Sorting a scratch index is cheaper than inserting thousands of disjoint
    # spans into a sorted Python list. Submit descriptors in original order.
    ends = sorted((p, p + n) for p, n in zip(local, sizes))
    if all(left[1] <= right[0] for left, right in zip(ends, ends[1:])):
        return [(0, len(local))]
    return split_overlaps([(p, 0, n) for p, n in zip(local, sizes)])
