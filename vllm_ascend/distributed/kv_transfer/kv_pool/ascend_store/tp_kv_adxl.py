"""Intra-host TP fan-out from the root's registered KV buffers."""
from array import array
import atexit
from bisect import bisect_right
import ctypes as C
import errno
import logging
import os
from pathlib import Path
import socket

from vllm_ascend import envs

log = logging.getLogger(__name__)
U64 = C.c_uint64
PTR = C.POINTER(U64)
U64_SIZE = C.sizeof(U64)


def words(data):
    return (U64 * len(data)).from_buffer(data) if data else (U64 * 0)()


class AdxlSetupError(RuntimeError):
    """Initialization failure agreed by every rank before data transfer."""


class NativeError(RuntimeError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"ADXL status={status}: {detail}")


class Native:
    def __init__(self, endpoint, regions):
        path = envs.VLLM_ASCEND_KV_ADXL_LIB
        if not path:
            raise ValueError("Set VLLM_ASCEND_KV_ADXL_LIB to the ADXL wrapper .so")
        path = Path(path).resolve(strict=True)
        self.timeout_ms = int(envs.VLLM_ASCEND_KV_ADXL_TIMEOUT_MS)
        if not 0 < self.timeout_ms <= 2147483647:
            raise ValueError("ADXL_TIMEOUT_MS must be a positive signed 32-bit integer")
        self.lib = C.CDLL(str(path))
        # Legacy deployments export only the five original entry points.
        version = getattr(self.lib, "kv_abi_version", None)
        if version is not None:
            version.argtypes = []
            version.restype = C.c_uint32
            abi = version()
            if abi != 1:
                raise ValueError(f"Unsupported ADXL wrapper ABI {abi}; expected 1")
        else:
            log.warning("ADXL wrapper %s has no ABI version; using legacy five-symbol ABI", path)
        self.lib.kv_error.argtypes = []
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
            detail = self.lib.kv_error() or b"no diagnostic supplied"
            raise NativeError(status, detail.decode(errors="replace"))

    def close(self):
        if self.handle:
            # The ABI does not specify that a failed close may be retried.
            handle, self.handle = self.handle, C.c_void_p()
            atexit.unregister(self.close)
            self.check(self.lib.kv_close(handle))

    def connect(self, peer):
        self.check(self.lib.kv_connect(self.handle, peer.encode(), self.timeout_ms))

    def read(self, dst, src, sizes, waves):
        local, remote, lengths = map(words, (dst, src, sizes))
        for start, end in waves:
            self.check(self.lib.kv_read(self.handle, local, remote, lengths, start, end, self.timeout_ms))


def agreed(rows, phase, exception_type=RuntimeError):
    errors = [(rank, row["error"]) for rank, row in enumerate(rows) if row.get("error")]
    if errors:
        raise exception_type(f"TP ADXL {phase} failed {errors}")


def open_endpoint(ip, regions):
    # The external ABI takes an endpoint string, not an already-bound fd.
    attempts = 3
    for attempt in range(attempts):
        with socket.socket() as sock:
            sock.bind((ip, 0))
            port = sock.getsockname()[1]
            endpoint = f"{ip}:{port}"
        try:
            return endpoint, Native(endpoint, regions)
        except NativeError as exc:
            busy = abs(exc.status) == errno.EADDRINUSE or "address already in use" in str(exc).lower()
            if not busy:
                # Some CANN versions report only a generic initialization status.
                # Check whether another listener acquired this exact endpoint.
                with socket.socket() as probe:
                    try:
                        probe.bind((ip, port))
                    except OSError as error:
                        busy = error.errno == errno.EADDRINUSE
            if not busy or attempt + 1 == attempts:
                raise


class Fanout:
    def __init__(self, broadcaster, regions, wave_fn):
        self.b = broadcaster
        self.waves = wave_fn
        self.plan = None
        self.native = None
        self.window = None
        try:
            self._initialize(regions)
        except AdxlSetupError:
            cleanup_error = None
            try:
                self.close()
            except Exception as exc:
                cleanup_error = repr(exc)
            # Fallback requires all local registrations to have rolled back.
            agreed(self.b._gather({"error": cleanup_error}), "initialization rollback")
            raise
        except Exception:
            self.close()
            raise

    def close(self):
        self.window = None
        if self.native is not None:
            native, self.native = self.native, None
            native.close()

    def _initialize(self, regions):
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
            ip = envs.VLLM_ASCEND_KV_ADXL_IP or os.getenv("VLLM_HOST_IP") or "127.0.0.1"
            endpoint, self.native = open_endpoint(ip, self.regions)
        except Exception as exc:
            error = repr(exc)
        pipe = envs.VLLM_ASCEND_KV_ADXL_PIPE2
        self.pipeline = pipe == "1"
        stream = envs.VLLM_ASCEND_KV_ADXL_STREAM if self.pipeline else ""
        try:
            if pipe not in ("0", "1"):
                raise ValueError("ADXL_PIPE2 must be 0 or 1")
            self.first_pct = int(envs.VLLM_ASCEND_KV_ADXL_FIRST_PCT) if self.pipeline and not stream else 50
            if not 0 <= self.first_pct <= 100:
                raise ValueError("ADXL first batch percentage must be between 0 and 100")
        except (ValueError, TypeError) as exc:
            error = error or repr(exc)
            self.first_pct = None
        rows = self.b._gather(dict(endpoint=endpoint, host=boot, error=error,
                                   config=(self.pipeline, self.first_pct, stream)))
        agreed(rows, "register", AdxlSetupError)
        if len({row["config"] for row in rows}) != 1:
            raise AdxlSetupError("ADXL pipeline configuration differs across TP ranks")
        if len({row["host"] for row in rows}) != 1 or len({row["endpoint"] for row in rows}) != len(rows):
            raise AdxlSetupError("ADXL requires distinct endpoints in one host TP group")
        if self.b.tp_rank != self.b.root_rank:
            try:
                self.native.connect(rows[self.b.root_rank]["endpoint"])
            except Exception as exc:
                error = repr(exc)
        agreed(self.b._gather({"error": error}), "connect", AdxlSetupError)
        if stream:
            from .tp_adxl_stream import Window
            self.window = Window.open(self.b, stream)
        log.info("[KVPool][TPAdxl] ready rank=%s root=%s endpoint=%s regions=%s",
                 self.b.tp_rank, self.b.root_rank, endpoint, len(self.regions))

    def prepare(self, addresses, lengths):
        from .tp_kv_broadcast import TPRequestError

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
        count = len(local) if error is None else None
        rows = self.b._gather(dict(error=error, source=source, count=count))
        agreed(rows, "descriptors", TPRequestError)
        source = rows[self.b.root_rank]["source"]
        if any(row["count"] != len(source) // U64_SIZE for row in rows) or len(source) % U64_SIZE:
            raise TPRequestError("wrong root address count")
        remote = array("Q")
        if not root:
            remote.frombytes(source)
        self.plan = (local, remote, sizes, waves)

    def finish(self):
        local, remote, sizes, waves = self.plan
        self.plan = None
        error = None
        try:
            if self.b.tp_rank != self.b.root_rank:
                self.native.read(local, remote, sizes, waves)
        except Exception as exc:
            error = repr(exc)
        agreed(self.b._gather({"error": error}), "read completion")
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
