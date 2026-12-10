# SPDX-License-Identifier: Apache-2.0
"""Import the real transfer modules with CPU substitutes for external runtimes."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
POOL = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"


def stub(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


class Rendezvous:
    """An isolated two-member CPU collective. Missing a participant times out."""
    def __init__(self):
        self.rows = [None, None]
        self.barrier = threading.Barrier(2, timeout=5)

    def gather(self, rank, value):
        self.rows[rank] = value
        self.barrier.wait()
        result = list(self.rows)
        self.barrier.wait()
        return result


class TestNdr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = patch.dict(sys.modules)
        cls.registry.start()
        cls.addClassCleanup(cls.registry.stop)
        # Isolate this fixture even in a process which imported real vLLM earlier.
        names = ["vllm_ascend", "torch", "vllm"]
        for name in list(sys.modules):
            if name.split(".")[0] in names:
                del sys.modules[name]
        for pkg in ["vllm_ascend", "vllm_ascend.distributed",
                    "vllm_ascend.distributed.kv_transfer", "vllm_ascend.distributed.kv_transfer.kv_pool", POOL]:
            sys.modules[pkg] = stub(pkg, __path__=[str(ROOT.joinpath(*pkg.split(".")))])
        for pkg in ["torch", "vllm", "vllm.distributed", "vllm.utils", "vllm.v1",
                    "vllm.v1.core", "vllm.v1.core.sched", "vllm.distributed.kv_transfer",
                    "vllm.distributed.kv_transfer.kv_connector", "vllm.distributed.kv_transfer.kv_connector.v1",
                    "vllm_ascend.distributed.device_communicators", POOL + ".backend"]:
            sys.modules[pkg] = stub(pkg, __path__=[])
        deps = {
            "torch.distributed": {},
            "vllm.distributed.parallel_state": {"get_tp_group": Mock()},
            "vllm.logger": {"logger": Mock()},
            "vllm.distributed.kv_events": {"BlockStored": object},
            "vllm.distributed.kv_transfer.kv_connector.v1.base": {
                "KVConnectorMetadata": object, "KVConnectorWorkerMetadata": object},
            "vllm.utils.math_utils": {"cdiv": lambda a, b: (a + b - 1) // b},
            "vllm.v1.core.kv_cache_utils": {"BlockHash": bytes, "BlockHashList": list,
                                            "maybe_convert_block_hash": bytes},
            "vllm.v1.core.sched.output": {"NewRequestData": object},
            "vllm_ascend.memcache_comm_fence": {"AttentionComputeStartGate": object},
            "vllm_ascend.distributed.device_communicators.pyhccl": {"PyHcclCommunicator": object},
            "vllm_ascend.distributed.device_communicators.pyhccl_wrapper": {
                "aclrtStream_t": object, "buffer_type": object, "hcclDataTypeEnum": object},
            POOL + ".backend.backend": {"Backend": object},
        }
        for name, attrs in deps.items():
            sys.modules[name] = stub(name, **attrs)
        sys.modules[POOL + ".backend"].__path__ = [str(ROOT.joinpath(*POOL.split("."), "backend"))]
        sys.modules["vllm_ascend.distributed.kv_transfer.utils"] = stub(
            "utils", __path__=[str(ROOT / "vllm_ascend/distributed/kv_transfer/utils")])
        sys.modules["mooncake"] = stub("mooncake", __path__=[])
        sys.modules["mooncake.store"] = stub("mooncake.store", ReplicateConfig=object)
        sys.modules["vllm.config"] = stub("vllm.config", ParallelConfig=object)
        sys.modules["vllm.utils.network_utils"] = stub("network_utils", get_ip=Mock())
        sys.modules["vllm.distributed.parallel_state"].get_world_group = Mock()
        sys.modules["vllm_ascend.distributed.parallel_state"] = stub("parallel_state", get_global_rank=Mock())
        cls.te = import_module("vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine")
        sys.modules.setdefault("regex", stub("regex"))  # Size parsing is outside this fixture.
        cls.backend = import_module(POOL + ".backend.mooncake_backend")
        cls.envs = import_module("vllm_ascend.envs")
        cls.broadcast = import_module(POOL + ".tp_kv_broadcast")
        cls.adxl = import_module(POOL + ".tp_kv_adxl")
        cls.pipeline = import_module(POOL + ".tp_adxl_pipeline")
        cls.stream = import_module(POOL + ".tp_adxl_stream")
        cls.transfer = import_module(POOL + ".kv_transfer")
        cls.config = import_module(POOL + ".config_data")

    def startup(self, rank_configs):
        # DP replicas each own their TP group. Test with both replicas live.
        groups = [Rendezvous() for _ in rank_configs]
        local = threading.local()
        def settings(name):
            if name == "VLLM_ASCEND_KV_TP_BROADCAST_GROUPS":
                return local.raw
            return getattr(self.envs, name)
        def all_gather(rows, obj, group):
            rows[:] = group.gather(local.rank, obj)
        def worker(dp, rank):
            local.rank = rank
            local.raw, load_async = rank_configs[dp][rank]
            local.group = groups[dp]
            try:
                return self.broadcast.agree_broadcast_groups(2, 1, load_async, False)
            except ValueError as exc:
                return str(exc)
        proxy = type("Settings", (), {"__getattr__": lambda _, k: settings(k)})()
        with patch.dict(os.environ, {}, clear=True), patch.multiple(
            self.broadcast, envs=proxy, dist=NS(all_gather_object=all_gather),
            get_tp_group=lambda: NS(cpu_group=local.group),
        ), ThreadPoolExecutor(max_workers=len(groups) * 2) as pool:
            tasks = [pool.submit(worker, dp, rank) for dp in range(len(groups)) for rank in range(2)]
            return [task.result(timeout=10) for task in tasks]

    def test_two_dp_replicas_agree_independently(self):
        self.assertEqual(self.startup([[("2,0", True), ("0,2", True)],
                                       [("1", True), ("1", True)]]),
                         [frozenset({0, 2})] * 2 + [frozenset({1})] * 2)

    def test_disabled_rank_rejects_with_peers(self):
        a, b = self.startup([[("", True), ("0", True)]])
        self.assertEqual(a, b)
        self.assertIn("Incompatible", a)

    def test_sync_rank_joins_error_agreement(self):
        a, b = self.startup([[("0", False), ("0", True)]])
        self.assertEqual(a, b)
        self.assertIn("load_async", a)

    def broadcaster(self, rank, group):
        obj = self.broadcast.TpKvBroadcaster.__new__(self.broadcast.TpKvBroadcaster)
        obj.tp_rank, obj.root_rank, obj.tp_size = rank, 0, 2
        obj._ready, obj._sequence, obj.mode = True, 0, "adxl_read"
        obj._gather = lambda value: group.gather(rank, value)
        return obj

    def test_mooncake_rejects_rdma_with_fabric_mem(self):
        with patch.dict(os.environ, {"ASCEND_ENABLE_USE_FABRIC_MEM": "1"}), patch.object(
            self.backend.MooncakeStoreConfig, "load_from_env", return_value=NS(protocol="rdma")
        ), patch.object(self.backend.MooncakeBackend, "_setup_store") as setup:
            with self.assertRaisesRegex(ValueError, "rdma requires"):
                self.backend.MooncakeBackend(None)
            setup.assert_not_called()

    def test_transfer_engine_reuse_and_protocol_conflict(self):
        te = self.te.GlobalTE()
        factory = Mock()
        factory.return_value.initialize.return_value = 0
        with patch.dict(sys.modules, {"mooncake.engine": stub("mooncake.engine", TransferEngine=factory)}):
            with ThreadPoolExecutor(max_workers=4) as pool:
                engines = list(pool.map(lambda _: te.get_transfer_engine("host", "nic", "rdma"), range(8)))
            self.assertTrue(all(engine is factory.return_value for engine in engines))
            factory.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "configuration mismatch"):
                te.get_transfer_engine("host", "nic", "ascend")

    def test_descriptor_mismatch_reaches_both_ranks(self):
        group = Rendezvous()
        def worker(rank):
            fan = self.adxl.Fanout.__new__(self.adxl.Fanout)
            fan.b, fan.starts, fan.ends = self.broadcaster(rank, group), [100], [200]
            fan.waves = self.broadcast.scatter_waves
            addresses = [100, 112] if rank else [100]
            with self.assertRaisesRegex(self.broadcast.TPRequestError, "wrong root address count"):
                fan.prepare([addresses], [[4] * len(addresses)])
            self.assertIsNone(fan.plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, range(2)))

    def test_empty_window_releases_no_store_keys(self):
        for rank in range(2):
            b = NS(tp_rank=rank, root_rank=0, tp_size=2, _sequence=1, _gather=lambda x: [x, x])
            fan = NS(b=b, plan=([], [], [], []))
            fan.pipeline_batches = self.pipeline.prepare(fan, [])
            self.assertEqual(fan.pipeline_batches, [])
            store = Mock()
            owner = NS(_tp_broadcaster=NS(adxl=fan), m_store=store)
            self.assertTrue(self.stream.Window(store, [1], 1).execute(owner, [], [], []))
            self.assertEqual(store.mock_calls, [])

    def test_pack_plan_keeps_bytes_across_descriptor_and_chunk_limits(self):
        start = 1024
        chunks = self.broadcast.build_pack_plan([start, start + 65540, 200000],
                                                [65540, 5, 9], 65542)
        self.assertEqual([chunk["bytes"] for chunk in chunks], [65542, 12])
        addresses = []
        for chunk in chunks:
            offset = 0
            for address, packed_offset, size in chunk["entries"]:
                self.assertEqual(packed_offset, offset)
                self.assertLessEqual(size, 65536)
                addresses.extend(range(address, address + size))
                offset += size
            self.assertEqual(offset, chunk["bytes"])
        self.assertEqual(addresses, list(range(start, start + 65545)) + list(range(200000, 200009)))

    def test_safe_cuts_respect_transitive_overlap_across_keys(self):
        sizes = [[8, 2], [8], [8], [4]]
        # Keys 0 and 2 overlap indirectly through key 1. Key 3 starts
        # exactly where key 2 ends, so that final boundary is safe.
        pointers = [100, 300, 106, 112, 120]
        lengths = [8, 2, 8, 8, 4]
        cuts = list(self.pipeline.safe_key_boundaries(sizes, pointers, lengths))
        self.assertEqual(cuts, [(3, 26)])
        self.assertEqual(self.pipeline.key_cut(sizes[:3], pointers[:-1], lengths[:-1]), 3)
        self.assertEqual(list(self.pipeline.safe_key_boundaries([[8]], [100], [8])), [])

    def test_root_and_peer_plan_from_the_same_source_layout(self):
        sizes = [[4, 4], [8], [8]]
        root_addresses = [100, 104, 106, 200]
        peer_addresses = [400, 500, 600, 700]
        for rank in (0, 1):
            with self.subTest(rank=rank):
                local, remote = ((root_addresses, peer_addresses) if rank == 0
                                 else (peer_addresses, root_addresses))
                fan = NS(b=NS(tp_rank=rank, root_rank=0), window=None, first_pct=25,
                         plan=(local, remote, [4, 4, 8, 8], [(0, 2), (2, 4)]))
                self.assertEqual(self.pipeline.prepare(fan, sizes),
                                 [(0, 2, [(0, 2), (2, 3)]), (2, 3, [(3, 4)])])

    def test_weighted_window_chooses_distinct_whole_key_cuts(self):
        sizes = [[4]] * 6
        fan = NS(b=NS(tp_rank=0, root_rank=0), window=NS(chunk_bytes=None, weights=[1, 2, 3]),
                 plan=([100, 104, 108, 112, 116, 120], [], [4] * 6, [(0, 6)]))
        self.assertEqual(self.pipeline.prepare(fan, sizes),
                         [(0, 1, [(0, 1)]), (1, 3, [(1, 3)]), (3, 6, [(3, 6)])])
        self.assertEqual(self.stream.split_ends(sizes, [(2, 8)], [1, 1, 1]), [2, 6])
        self.assertEqual(self.stream.split_ends(sizes, [], [1]), [6])

    def test_byte_window_keeps_oversize_key_intact(self):
        sizes = [[5], [4], [11], [3]]
        fan = NS(b=NS(tp_rank=0, root_rank=0), window=NS(chunk_bytes=8),
                 plan=([100, 110, 120, 140], [], [5, 4, 11, 3], [(0, 4)]))
        self.assertEqual(self.pipeline.prepare(fan, sizes),
                         [(0, 1, [(0, 1)]), (1, 2, [(1, 2)]),
                          (2, 3, [(2, 3)]), (3, 4, [(3, 4)])])
        self.assertEqual(self.stream.byte_ends([[4], [4]], [(1, 4)], 8), [2])
        self.assertEqual(self.stream.byte_ends([[4], [4], [8]], [(1, 4), (2, 8)], 8), [2, 3])

    def test_window_opens_only_after_configuration_validation(self):
        broadcaster = object()
        with patch.object(self.stream, "open_store") as open_store:
            for config in ([], {"weights": [1]}, {"depth": 0, "weights": [1]},
                           {"depth": 1}, {"depth": 1, "chunk_bytes": 8, "weights": [1]},
                           {"depth": 1, "chunk_bytes": True}, {"depth": 1, "weights": [1, 0]}):
                with self.subTest(config=config), self.assertRaises(self.adxl.AdxlSetupError):
                    self.stream.Window.open(broadcaster, json.dumps(config))
            open_store.assert_not_called()
            for config in ({"depth": 2, "chunk_bytes": 8}, {"depth": 2, "weights": [1, 3]}):
                with self.subTest(config=config):
                    window = self.stream.Window.open(broadcaster, json.dumps(config))
                    self.assertEqual(window.depth, 2)
                    self.assertEqual(window.chunk_bytes, config.get("chunk_bytes"))
                    self.assertEqual(window.weights, config.get("weights"))
                    self.assertIs(window.store, open_store.return_value)

    def test_peer_read_failure_publishes_negative_ack_before_drain(self):
        control_store = Mock()
        control_store.get.side_effect = [b"1", b"0"]
        broadcaster = NS(tp_rank=1, root_rank=0, tp_size=2, _sequence=17,
                         _gather=Mock(side_effect=lambda state: [(False, None), state]))
        native = Mock()
        native.read.side_effect = RuntimeError("peer read failed")
        fan = NS(b=broadcaster, native=native, plan=([100, 200], [300, 400], [8, 8], []),
                 pipeline_batches=[(0, 1, [(0, 1)]), (1, 2, [(1, 2)])])
        owner = NS(_tp_broadcaster=NS(adxl=fan))
        window = self.stream.Window(control_store, [1, 1], 1)
        events = Mock()
        events.attach_mock(control_store.set, "publish")
        events.attach_mock(broadcaster._gather, "drain")
        with self.assertRaisesRegex(RuntimeError, "peer read failed"):
            window.execute(owner, ["a", "b"], [[100], [200]], [[8], [8]])
        native.read.assert_called_once_with([100, 200], [300, 400], [8, 8], [(0, 1)])
        control_store.set.assert_called_once_with("q17/0/ack1", self.stream.FAILED)
        broadcaster._gather.assert_called_once_with((False, repr(native.read.side_effect)))
        self.assertEqual([event[0] for event in events.mock_calls], ["publish", "drain"])
        control_store.delete_key.assert_not_called()

    def test_partial_sync_hit_and_receive_only_step(self):
        for hit, sync, skip, expected in [(4, True, False, True), (8, True, False, False),
                                          (4, False, False, False), (4, True, True, False)]:
            with self.subTest(hit=hit, sync=sync, skip=skip):
                tracker = NS(req_id="req", token_len=8, num_saved_tokens=0, last_block_gva=None,
                             token_ids=[], num_prompt_tokens=8, allocated_block_ids_by_group=[[1, 2]],
                             allocated_block_ids=[1, 2], block_gvas=[], gva_block_offset=0)
                spec = NS(can_load=True, kvpool_cached_tokens=hit, kvpool_store_skip_tokens=None)
                result = self.config.ReqMeta.from_request_tracker(
                    tracker, 4, spec, skip_save=skip, block_hashes=[b"a", b"b"],
                    allow_loaded_suffix_save=sync)
                np.testing.assert_array_equal(result.block_ids_np, [1, 2])
                self.assertEqual(result.can_save, expected)
                self.assertEqual(tracker.num_saved_tokens, 8 if expected else 0)

    def test_bad_get_result_preserves_flat_block_ids(self):
        req = NS(req_id="r", block_ids_by_group=[[1, 2]])
        for ret, failed in [(None, {1, 2}), ([0], {1, 2}), ([0, -1], {2}), ([0, 0], set())]:
            self.assertEqual(self.transfer.failed_get_blocks(req, ret, [1, 2]), failed)

    def test_hybrid_failure_stops_receivers_and_reaches_worker_poll(self):
        group = Rendezvous()
        receivers = []
        for rank in range(2):
            db = Mock(group_block_len={0: [8]})
            db.process_token_key_strings_with_block_ids.side_effect = (
                lambda n, hashes, ids, mask, **kw: [(0, 1, "key", b"h", ids[0])])
            backend = Mock()
            backend.get.return_value = [-1] if rank else [0]
            rx = self.transfer.KVCacheStoreRecvingThread(backend, db, 1, rank, 2, broadcast_groups=())
            rx._tp_broadcaster = self.broadcaster(rank, group)
            rx._tp_broadcast_root_rank = 0
            rx._tp_broadcast_group_ids = {1}
            rx._skip_null_blocks = Mock(return_value=False)
            rx._prepare_value = lambda *a, block_id, **kw: ([128], [8], block_id)
            request = NS(req_id="hybrid", kv_cache_group_ids=[0, 1], block_ids_by_group=[[1], [2]],
                         block_hashes=[b"h"], load_spec=NS(token_len=1, vllm_cached_tokens=0))
            rx.add_request(request)
            receivers.append(rx)
        for rx in receivers:
            rx.start()
        for rx in receivers:
            rx.join(timeout=8)
            self.assertFalse(rx.is_alive())
            self.assertEqual(rx.request_queue.unfinished_tasks, 0)
            self.assertEqual(rx.finished_requests, set())
            self.assertEqual(rx.m_store.get.call_count, 1)
            with self.assertRaisesRegex(self.transfer.KVReceiveError, "Hybrid KV GET failed"):
                rx.get_and_clear_finished_requests({"hybrid"})

    def test_fallback_adxl_uses_local_get(self):
        db = Mock(group_block_len={0: [8]})
        backend = Mock()
        backend.get.return_value = [0]
        rx = self.transfer.KVCacheStoreRecvingThread(backend, db, 1, 1, 2, broadcast_groups=())
        broadcaster = self.broadcaster(1, None)
        broadcaster._strict = False
        broadcaster._initialization_failed("ADXL", ["missing runtime"])
        rx._tp_broadcaster, rx._tp_broadcast_root_rank = broadcaster, 0
        rx._handle_broadcast_group_entries(NS(req_id="r", block_ids_by_group=[[5]]),
                                           ["key"], [[128]], [[8]], [5])
        backend.get.assert_called_once_with(["key"], [[128]], [[8]])
        broadcaster._strict = True
        with self.assertRaisesRegex(RuntimeError, "strict=1"):
            broadcaster._initialization_failed("ADXL", ["missing runtime"])

    def test_sender_waits_for_forward_and_puts_only_new_chunk(self):
        db = Mock(group_block_len={0: [8]}, group_cache_families={"kv": {}})
        db.store_mask.return_value = [[True, True]]
        db.process_token_key_strings_with_block_ids.side_effect = (
            lambda *a, chunk_filter, **kw: [(i, i + 4, str(i), b"h", i // 4) for i in (0, 4)
                                           if chunk_filter(i)])
        owner = self.transfer.KVCacheStoreSendingThread.__new__(self.transfer.KVCacheStoreSendingThread)
        owner.tp_rank, owner.dcp_size, owner.put_step = 0, 1, 1
        owner.group_uses_align_state, owner.enable_kv_event = [False], False
        owner.token_database, owner.kv_role, owner.block_size = db, "kv_both", 4
        order = []
        owner.m_store = NS(put=lambda keys, aa, ss: order.append(keys))
        owner.lookup = lambda keys: [False] * len(keys)
        owner._skip_null_blocks = Mock(return_value=False)
        owner._prepare_value = Mock(return_value=([128], [8], 1))
        req = NS(req_id="r", token_len_chunk=8, num_prompt_tokens=8,
                 current_event=NS(synchronize=lambda: order.append("forward complete")),
                 load_spec=NS(vllm_cached_tokens=0, kvpool_store_skip_tokens=4, kvpool_cached_tokens=4),
                 kv_cache_group_ids=[0], block_ids_by_group=[[0, 1]], block_hashes=[b"a", b"b"])
        owner._handle_stored_request(req)
        self.assertEqual(order, ["forward complete", ["4"]])

    def test_address_in_use_retry_is_bounded(self):
        err = self.adxl.NativeError(-errno.EADDRINUSE, "busy")
        with patch.object(self.adxl, "Native", side_effect=err) as native:
            with self.assertRaises(self.adxl.NativeError):
                self.adxl.open_endpoint("127.0.0.1", [])
            self.assertEqual(native.call_count, 3)
        with patch.object(self.adxl, "Native", side_effect=self.adxl.NativeError(-1, "bad")) as native:
            with self.assertRaises(self.adxl.NativeError):
                self.adxl.open_endpoint("127.0.0.1", [])
            native.assert_called_once()

    def test_setup_error_rolls_back_before_fallback(self):
        native = Mock()
        def fail(fan, _):
            fan.native = native
            raise self.adxl.AdxlSetupError("connect failed")
        b = NS(_gather=Mock(side_effect=lambda x: [x, x]))
        with patch.object(self.adxl.Fanout, "_initialize", fail):
            with self.assertRaisesRegex(self.adxl.AdxlSetupError, "connect failed"):
                self.adxl.Fanout(b, [], None)
        native.close.assert_called_once()
        b._gather.assert_called_once_with({"error": None})

    @unittest.skipUnless(shutil.which("cc"), "ABI test requires a C compiler")
    def test_native_abi_null_error_timeout_and_failed_close(self):
        # A test fixture only. Use a real CDLL so ctypes marshals the calls.
        source = """
        #include <stdint.h>
        #include <stddef.h>
        const char *kv_error(void) { return NULL; }
        int kv_open(const char *s, uint64_t *a, uint64_t *n, size_t k, void **h) {
            if (k!=1 || a[0]!=128 || n[0]!=32) return -1;
            *h=(void*)1; return 0;
        }
        int kv_connect(void *h, const char *s, int ms) { return ms==456 ? 0 : -2; }
        int kv_read(void *h,uint64_t *d,uint64_t *s,uint64_t *n,size_t lo,size_t hi,int ms) {
            return ms==456 && lo==0 && hi==1 && n[0]==8 ? 0 : -3;
        }
        int closes=0;
        int kv_close(void *h) { ++closes; return -17; }
        """
        from array import array
        import ctypes
        with tempfile.TemporaryDirectory() as tmp:
            so = str(Path(tmp) / "fixture.so")
            subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", so],
                           input=source, text=True, check=True)
            with patch.dict(os.environ, {"VLLM_ASCEND_KV_ADXL_LIB": so, "VLLM_ASCEND_KV_ADXL_TIMEOUT_MS": "456"}):
                native = self.adxl.Native("127.0.0.1:1234", [(128, 32)])
            native.connect("peer")
            native.read(array("Q", [128]), array("Q", [256]), array("Q", [8]), [(0, 1)])
            with self.assertRaisesRegex(self.adxl.NativeError, "status=-17: no diagnostic"):
                native.close()
            native.close()
            self.assertEqual(ctypes.c_int.in_dll(native.lib, "closes").value, 1)


if __name__ == "__main__":
    unittest.main()
