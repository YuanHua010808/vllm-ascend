# SPDX-License-Identifier: Apache-2.0
"""CPU checks for TP transfer planning, submission order, and failure handling.

Hardware imports are omitted when loading the broadcaster; its real planner and
submission methods run with fake streams, kernels, and HCCL calls.
"""
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / 'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store'


def load_source(filename, **globals_):
    tree = ast.parse((SOURCE / filename).read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Import) and any(alias.name.startswith('torch') for alias in node.names)
        or isinstance(node, ast.ImportFrom) and (node.module or '').startswith(('torch', 'vllm'))
    )]
    namespace = dict(globals_)
    exec(compile(tree, filename, 'exec'), namespace)
    return SimpleNamespace(**namespace)


class TestTransferControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.broadcast = load_source('tp_kv_broadcast.py')
        cls.pipeline = load_source('tp_adxl_pipeline.py')
        cls.stream = load_source('tp_adxl_stream.py')

    def test_pack_plan_preserves_byte_order_and_capacity(self):
        chunks = self.broadcast.build_pack_plan([100, 120, 400], [20, 30, 10], 32)
        self.assertEqual([chunk['bytes'] for chunk in chunks], [32, 28])
        actual = [address + i for c in chunks for address, _, size in c['entries'] for i in range(size)]
        self.assertEqual(actual, list(range(100, 150)) + list(range(400, 410)))
        for chunk in chunks:
            self.assertEqual(sum(size for _, _, size in chunk['entries']), chunk['bytes'])

    def test_overlap_scatter_preserves_write_order(self):
        chunks = self.broadcast.build_pack_plan([100, 105, 200], [10, 10, 10], 64)
        self.assertEqual(chunks[0]['waves'], [(0, 1), (1, 3)])

    def test_invalid_descriptor_is_rejected(self):
        for args in [([0], [1], 32), ([100], [0], 32), ([100], [1], 0), ([100], [], 32)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.broadcast.build_pack_plan(*args)

    def test_packed_submission_and_completion_order(self):
        for rank in [0, 1]:
            with self.subTest(rank=rank):
                calls = []
                stream = SimpleNamespace(npu_stream=1, synchronize=lambda: calls.append('sync'))
                torch = SimpleNamespace(npu=SimpleNamespace(device=lambda _: nullcontext(), stream=lambda _: nullcontext()))
                module = load_source('tp_kv_broadcast.py', torch=torch,
                                     buffer_type=lambda x: x, aclrtStream_t=lambda x: x,
                                     hcclDataTypeEnum=SimpleNamespace(hcclUint8=0))
                broadcaster = module.TpKvBroadcaster.__new__(module.TpKvBroadcaster)
                class Table:
                    def __getitem__(self, index):
                        return index[0]
                class Kernel:
                    def __getitem__(self, grid):
                        return lambda src, dst, sizes, **kwargs: calls.append('pack' if src == 0 else 'scatter')
                broadcaster._ready = True
                broadcaster._device = 0
                broadcaster.tp_rank = rank
                broadcaster.shard_bytes = 8
                broadcaster._stream = stream
                broadcaster._stage = SimpleNamespace(data_ptr=lambda: 1000)
                broadcaster._copy_kernel = Kernel()
                broadcaster._comm = SimpleNamespace(comm=1, hccl=SimpleNamespace(hcclBroadcast=lambda *args, **kwargs: calls.append('broadcast')))
                broadcaster._packed_request = dict(table=Table(), host=object(), chunks=[
                    dict(first=0, bytes=12, entries=[(100, 0, 12)], waves=[(0, 1)]),
                    dict(first=1, bytes=4, entries=[(200, 0, 4)], waves=[(0, 1)]),
                ])
                self.assertTrue(broadcaster._broadcast_packed([], [], src=0))
                expected = (['pack', 'broadcast', 'broadcast', 'pack', 'broadcast', 'sync'] if rank == 0
                            else ['broadcast', 'broadcast', 'scatter', 'broadcast', 'scatter', 'sync'])
                self.assertEqual(calls, expected)
                self.assertIsNone(broadcaster._packed_request)

    def pipeline_owner(self, rank, status=None, read_error=None):
        read = Mock(side_effect=read_error)
        b = SimpleNamespace(tp_rank=rank, root_rank=0, broadcast_result=Mock(return_value=status or [0]),
                            _gather=Mock(side_effect=lambda error: [None, error]))
        fan = SimpleNamespace(b=b, window=None, plan=([100, 200], [300, 400], [8, 8], []),
                              pipeline_batches=[(0, 1, [(0, 1)]), (1, 2, [(1, 2)])], native=SimpleNamespace(read=read))
        return SimpleNamespace(_tp_broadcaster=SimpleNamespace(adxl=fan), m_store=SimpleNamespace(get=Mock(return_value=[0])))

    def test_pipeline_root_gets_every_batch_and_drains(self):
        owner = self.pipeline_owner(0)
        self.assertTrue(self.pipeline.execute(owner, ['a', 'b'], [[100], [200]], [[8], [8]]))
        self.assertEqual(owner.m_store.get.call_count, 2)
        fan = owner._tp_broadcaster.adxl
        fan.native.read.assert_not_called()
        fan.b._gather.assert_called_once_with(None)
        self.assertIsNone(fan.plan)

    def test_pipeline_peer_reads_every_batch(self):
        owner = self.pipeline_owner(1)
        self.assertTrue(self.pipeline.execute(owner, ['a', 'b'], [[100], [200]], [[8], [8]]))
        owner.m_store.get.assert_not_called()
        self.assertEqual(owner._tp_broadcaster.adxl.native.read.call_count, 2)

    def test_pipeline_failed_get_skips_reads_and_drains(self):
        owner = self.pipeline_owner(1, status=[1])
        self.assertFalse(self.pipeline.execute(owner, ['a', 'b'], [[100], [200]], [[8], [8]]))
        fan = owner._tp_broadcaster.adxl
        fan.native.read.assert_not_called()
        fan.b._gather.assert_called_once_with(None)

    def test_pipeline_read_error_is_reported_after_drain(self):
        owner = self.pipeline_owner(1, read_error=RuntimeError('read failed'))
        with self.assertRaisesRegex(RuntimeError, 'ADXL pipeline read failure'):
            self.pipeline.execute(owner, ['a', 'b'], [[100], [200]], [[8], [8]])
        fan = owner._tp_broadcaster.adxl
        self.assertEqual(fan.native.read.call_count, 1)
        self.assertEqual(fan.b._gather.call_count, 1)

    def test_window_root_drains_ack_before_key_deletion(self):
        calls = []
        class Store:
            def multi_get(self, keys):
                calls.append(('ack', keys))
                return [b'1'] * len(keys)
            def set(self, key, value):
                calls.append(('set', key))
            def delete_key(self, key):
                calls.append(('delete', key))
        b = SimpleNamespace(tp_rank=0, root_rank=0, tp_size=2, _sequence=1,
                            _gather=lambda state: [state, (True, None)])
        fan = SimpleNamespace(b=b, plan=([100, 200, 300], [], [8, 8, 8], []),
                              pipeline_batches=[(i, i+1, []) for i in range(3)])
        owner = SimpleNamespace(_tp_broadcaster=SimpleNamespace(adxl=fan),
                                m_store=SimpleNamespace(get=Mock(return_value=[0])))
        window = self.stream.Window(Store(), [1, 1, 1], 1)
        self.assertTrue(window.execute(owner, ['a', 'b', 'c'], [[100], [200], [300]], [[8], [8], [8]]))
        self.assertEqual(owner.m_store.get.call_count, 3)
        acks = [i for i, event in enumerate(calls) if event[0] == 'ack']
        deletes = [i for i, event in enumerate(calls) if event[0] == 'delete']
        self.assertEqual(len(acks), 2)
        self.assertLess(max(acks), min(deletes))

    def test_window_failed_ready_skips_read_and_drains(self):
        b = SimpleNamespace(tp_rank=1, root_rank=0, tp_size=2, _sequence=1,
                            _gather=Mock(side_effect=lambda state: [(False, None), state]))
        read = Mock()
        fan = SimpleNamespace(b=b, plan=([100], [200], [8], []),
                              pipeline_batches=[(0, 1, [(0, 1)])], native=SimpleNamespace(read=read))
        owner = SimpleNamespace(_tp_broadcaster=SimpleNamespace(adxl=fan))
        window = self.stream.Window(SimpleNamespace(get=lambda key: b'0'), [1], 1)
        self.assertFalse(window.execute(owner, ['a'], [[100]], [[8]]))
        read.assert_not_called()
        b._gather.assert_called_once_with((False, None))


if __name__ == '__main__':
    unittest.main()
