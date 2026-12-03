"""适配层测试：三态区分、双入口等价、顺序恢复、失败说明、流式内存边界。

运行：.venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adapter_layer import (  # noqa: E402
    AdaptError,
    BatchRequest,
    CapacityExceeded,
    FixedBufferEntry,
    MemoryBudgetExceeded,
    MemoryLedger,
    ModelSession,
    MultiTensorEntry,
    Row,
    StreamingInferencer,
    classify,
    naive_materialize_peak,
)
from adapter_layer.model_builder import CLASSES, save_model  # noqa: E402

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "tiny_seq_cls.onnx"))
CAP_BATCH, CAP_LEN = 8, 16


def _feat(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


class ModelFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.exists(MODEL_PATH):
            save_model(MODEL_PATH)
        cls.session = ModelSession(MODEL_PATH)
        cls.reg = cls.session.registry

    def _entries(self, budget: int = 10**9):
        return (
            MultiTensorEntry(self.session, MemoryLedger(budget)),
            FixedBufferEntry(self.session, MemoryLedger(budget), CAP_BATCH, CAP_LEN),
        )


class TestFieldStates(ModelFixture):
    def test_four_way_classification(self):
        self.assertEqual(classify(None).value, "missing")
        self.assertEqual(classify(np.zeros((0, 4), np.float32)).value, "empty")
        self.assertEqual(classify(np.zeros((2, 4), np.float32)).value, "zero")
        self.assertEqual(classify(np.array([[0.0, 1.0]], np.float32)).value, "nonzero")

    def test_missing_vs_zero_are_distinct_states_but_equal_outputs(self):
        tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int64)
        lengths = np.array([3, 2], dtype=np.int64)
        p_missing = self.session.run({"token_ids": tokens, "lengths": lengths})
        p_zero = self.session.run({
            "token_ids": tokens, "lengths": lengths,
            "features": np.zeros((2, 4), np.float32),
        })
        p_nonzero = self.session.run({
            "token_ids": tokens, "lengths": lengths,
            "features": _feat([[1, 0, 0, 0], [0, 0, 0, 2]]),
        })
        # 状态不同
        self.assertEqual(classify(None), classify(None))
        self.assertNotEqual(classify(None), classify(np.zeros((2, 4), np.float32)))
        # 缺失走 else 分支、全零走 then 分支，数值恰好相等
        self.assertTrue(np.allclose(p_missing, p_zero))
        # 非零特征改变结果
        self.assertFalse(np.allclose(p_zero, p_nonzero))

    def test_empty_tensor_batch_zero(self):
        p = self.session.run({
            "token_ids": np.zeros((0, 0), np.int64),
            "lengths": np.zeros((0,), np.int64),
            "features": np.zeros((0, 4), np.float32),
        })
        self.assertEqual(p.shape, (0, CLASSES))


class TestTwoEntriesEquivalence(ModelFixture):
    def _homogeneous_requests(self):
        return {
            "with_nonzero_features": BatchRequest([
                Row([1, 2, 3, 4, 5], _feat([0.1, 0.2, 0.3, 0.4])),
                Row([6, 7], _feat([0.9, 0.1, 0.2, 0.3])),
                Row([3, 1, 4, 2], _feat([1.0, 0.0, 0.0, 0.0])),
                Row([7], _feat([0.0, 0.0, 0.0, 0.5])),
            ]),
            "all_missing": BatchRequest([Row([1, 2, 3]), Row([4, 5]), Row([6])]),
            "all_zero_features": BatchRequest([
                Row([1, 2, 3], np.zeros(4, np.float32)),
                Row([4], np.zeros(4, np.float32)),
            ]),
            "empty_batch": BatchRequest([]),
        }

    def test_empty_batch_through_both_entries(self):
        entry_a, entry_b = self._entries()
        pa, meta_a = entry_a.infer(BatchRequest([]))
        pb, meta_b = entry_b.infer(BatchRequest([]))
        self.assertEqual(pa.shape, (0, CLASSES))
        self.assertEqual(pb.shape, (0, CLASSES))
        self.assertEqual(meta_a["feature_state"], "empty")
        self.assertEqual(meta_b["feature_state"], "empty")
        self.assertTrue(np.array_equal(pa, pb))

    def test_same_input_same_result_both_entries(self):
        entry_a, entry_b = self._entries()
        for name, req in self._homogeneous_requests().items():
            with self.subTest(case=name):
                pa, meta_a = entry_a.infer(req)
                pb, meta_b = entry_b.infer(req)
                self.assertEqual(pa.shape, pb.shape)
                # 严格数值一致（填充 id=0 嵌入为零，无路径差异）
                self.assertTrue(np.array_equal(pa, pb), f"{name} 两入口结果不一致")
                self.assertEqual(meta_a["feature_state"], meta_b["feature_state"])

    def test_mixed_presence_only_fixed_buffer(self):
        mixed = BatchRequest([
            Row([1, 2, 3, 4, 5], _feat([0.1, 0.2, 0.3, 0.4])),
            Row([6, 7]),                                   # 缺失
            Row([3, 1, 4, 2], _feat([0.9, 0.1, 0.2, 0.3])),
            Row([7]),                                      # 缺失
        ])
        entry_a, entry_b = self._entries()
        with self.assertRaises(AdaptError) as cm:
            entry_a.infer(mixed)
        self.assertEqual(cm.exception.code, "E_MIXED_OPTIONAL")
        pb, meta = entry_b.infer(mixed)
        self.assertTrue(meta["mixed_presence"])
        # presence 按"排序后位置"排列：长度 1 的两行（原 1、3，缺失）排在前
        presence_by_original = [False] * len(mixed)
        for packed_pos, original_idx in enumerate(meta["order"]):
            presence_by_original[original_idx] = meta["presence"][packed_pos]
        self.assertEqual(presence_by_original, [True, False, True, False])

    def test_oversized_length_only_multi_tensor(self):
        long_req = BatchRequest([Row(list(range(1, 8)) * 4)])  # 长度 28 > CAP_LEN
        entry_a, entry_b = self._entries()
        pa, _ = entry_a.infer(long_req)  # 动态 T，可跑
        self.assertEqual(pa.shape, (1, CLASSES))
        with self.assertRaises(CapacityExceeded) as cm:
            entry_b.infer(long_req)
        self.assertEqual(cm.exception.code, "E_CAP_LEN")

    def test_order_restoration_with_varied_lengths(self):
        entry_a, entry_b = self._entries()
        req = BatchRequest([
            Row([1, 2, 3, 4, 5], _feat([0.1, 0.2, 0.3, 0.4])),
            Row([6, 7]),
            Row([3, 1, 4, 2], _feat([0.9, 0.1, 0.2, 0.3])),
            Row([7]),
            Row([2, 2, 2]),
        ])
        pb, meta = entry_b.infer(req)
        # 逆置换是排序置换的真逆
        order = meta["order"]
        inverse = meta["inverse"]
        for packed, original in enumerate(order):
            self.assertEqual(inverse[original], packed)
        # 逐行对照（按各行真实 presence），验证输出恢复到原顺序
        for i, row in enumerate(req.rows):
            ref, _ = entry_a.infer(BatchRequest([row]))
            self.assertTrue(np.allclose(pb[i], ref[0], atol=1e-7),
                            f"第 {i} 行顺序恢复错误")

    def test_all_zero_token_row_uses_pad_embedding_safely(self):
        # 空 token 行（length=0）不除零；两入口对同构请求结果一致
        entry_a, entry_b = self._entries()
        req = BatchRequest([
            Row([], _feat([0.1, 0.2, 0.3, 0.4])),
            Row([1, 2], _feat([0.5, 0.5, 0.5, 0.5])),
        ])
        pa, _ = entry_a.infer(req)
        pb, _ = entry_b.infer(req)
        self.assertTrue(np.array_equal(pa, pb))
        self.assertTrue(np.isfinite(pa).all())

    def test_empty_token_row_in_mixed_batch(self):
        # 空 token 行与特征缺失行在混合批（仅固定缓冲入口）中各自正确处理
        _, entry_b = self._entries()
        req = BatchRequest([
            Row([], _feat([0.1, 0.2, 0.3, 0.4])),  # 空张量 token + 有特征
            Row([1, 2]),                            # 有 token + 特征缺失
        ])
        pb, _ = entry_b.infer(req)
        self.assertTrue(np.isfinite(pb).all())
        self.assertEqual(pb.shape, (2, CLASSES))


class TestFailureExplanations(ModelFixture):
    def _expect_code(self, code: str, fn):
        with self.assertRaises(AdaptError) as cm:
            fn()
        self.assertEqual(cm.exception.code, code)
        text = cm.exception.explain()
        self.assertIn("图中约束", text)
        return text

    def test_required_missing(self):
        self._expect_code("E_REQUIRED_MISSING", lambda: self.reg.validate_request(
            {"token_ids": np.zeros((2, 3), np.int64)}))

    def test_dtype_mismatch(self):
        self._expect_code("E_DTYPE", lambda: self.reg.validate_request({
            "token_ids": np.zeros((2, 3), np.int32),
            "lengths": np.zeros(2, np.int64),
        }))

    def test_rank_mismatch(self):
        self._expect_code("E_RANK", lambda: self.reg.validate_request({
            "token_ids": np.zeros(3, np.int64),
            "lengths": np.zeros(3, np.int64),
        }))

    def test_static_dim_mismatch(self):
        self._expect_code("E_DIM_STATIC", lambda: self.reg.validate_request({
            "token_ids": np.zeros((2, 3), np.int64),
            "lengths": np.zeros(2, np.int64),
            "features": np.zeros((2, 3), np.float32),  # F 图中为 4
        }))

    def test_symbolic_binding_conflict(self):
        self._expect_code("E_SYMBOL_BIND", lambda: self.reg.validate_request({
            "token_ids": np.zeros((2, 3), np.int64),
            "lengths": np.zeros(3, np.int64),  # B 冲突
        }))

    def test_id_out_of_vocab(self):
        self._expect_code("E_ID_RANGE", lambda: self.reg.validate_request({
            "token_ids": np.array([[1, 9]], np.int64),
            "lengths": np.array([2], np.int64),
        }))

    def test_length_exceeds_T(self):
        self._expect_code("E_LENGTH_RANGE", lambda: self.reg.validate_request({
            "token_ids": np.zeros((2, 3), np.int64),
            "lengths": np.array([4, 1], np.int64),
        }))

    def test_unknown_field(self):
        self._expect_code("E_UNKNOWN_FIELD",
                          lambda: self.reg.validate_field("ghost", np.zeros(1)))

    def test_capacity_failures_reference_graph(self):
        _, entry_b = self._entries()
        with self.assertRaises(CapacityExceeded) as cm:
            entry_b.infer(BatchRequest([Row([1])] * (CAP_BATCH + 1)))
        self.assertEqual(cm.exception.code, "E_CAP_BATCH")
        self.assertIn("CAP_BATCH", cm.exception.explain())
        with self.assertRaises(CapacityExceeded) as cm:
            entry_b.infer(BatchRequest([Row([1] * (CAP_LEN + 1))]))
        self.assertEqual(cm.exception.code, "E_CAP_LEN")


class TestStreamingMemory(ModelFixture):
    @staticmethod
    def _rows(n: int):
        rng = np.random.default_rng(7)
        for i in range(n):
            length = int(rng.integers(1, 12))
            tokens = rng.integers(1, 8, size=length).tolist()
            kind = i % 3
            if kind == 0:
                yield Row(tokens)
            elif kind == 1:
                yield Row(tokens, np.zeros(4, np.float32))
            else:
                yield Row(rng.integers(1, 8, size=length).tolist(),
                          rng.normal(size=4).astype(np.float32))

    def test_streaming_peak_within_budget_and_correct(self):
        n, cap_b, cap_l = 200, 16, 12
        rows = list(self._rows(n))
        buf_bytes = cap_b * cap_l * 8 + cap_b * 8 + cap_b * 4 * 4 + cap_b
        out_bytes = n * CLASSES * 4
        budget = buf_bytes + out_bytes + 64

        ledger = MemoryLedger(budget)
        entry = FixedBufferEntry(self.session, ledger, cap_b, cap_l)
        result = StreamingInferencer(entry, ledger).run_stream(iter(rows), n, CLASSES)

        self.assertLessEqual(result.peak_bytes, budget)
        self.assertEqual(len(result.chunk_reports), int(np.ceil(n / cap_b)))
        self.assertTrue(all(r["rows"] <= cap_b for r in result.chunk_reports))

        # 与多张量入口（按同质性分段）对照
        ref = np.zeros((n, CLASSES), np.float32)
        entry_a = MultiTensorEntry(self.session, MemoryLedger(10**9))
        i = 0
        while i < n:
            j = i
            present = rows[i].features is not None
            while j < n and (rows[j].features is not None) == present:
                j += 1
            ref[i:j], _ = entry_a.infer(BatchRequest(rows[i:j]))
            i = j
        self.assertTrue(np.allclose(result.probs, ref, atol=1e-7))

    def test_streaming_uses_far_less_than_naive_materialization(self):
        n, cap_b, cap_l = 500, 16, 12
        rows = list(self._rows(n))
        buf_bytes = cap_b * cap_l * 8 + cap_b * 8 + cap_b * 4 * 4 + cap_b
        budget = buf_bytes + n * CLASSES * 4 + 64
        ledger = MemoryLedger(budget)
        entry = FixedBufferEntry(self.session, ledger, cap_b, cap_l)
        result = StreamingInferencer(entry, ledger).run_stream(iter(rows), n, CLASSES)
        naive = naive_materialize_peak(self.session, rows)
        self.assertLess(result.peak_bytes, naive * 0.25)  # 至少省 75%

    def test_tight_budget_rejects_before_allocation(self):
        n, cap_b, cap_l = 200, 16, 12
        buf_bytes = cap_b * cap_l * 8 + cap_b * 8 + cap_b * 4 * 4 + cap_b
        tight = MemoryLedger(buf_bytes + 100)  # 放不下完整输出累积区
        entry = FixedBufferEntry(self.session, tight, cap_b, cap_l)
        with self.assertRaises(MemoryBudgetExceeded) as cm:
            StreamingInferencer(entry, tight).run_stream(self._rows(n), n, CLASSES)
        # 拒绝时实际占用从未越过预算
        self.assertLessEqual(cm.exception.current, cm.exception.budget)
        self.assertLessEqual(tight.peak, tight.budget)


if __name__ == "__main__":
    unittest.main(verbosity=2)
