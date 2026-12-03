"""两套推理入口，共用同一个 onnxruntime 会话。

入口 A（多张量入口 MultiTensorEntry）：
    每次请求按批内最大长度动态构造命名张量，optional 字段按状态决定喂/不喂。
    支持任意长度（受模型图本身约束），只接受 features 全存在或全缺失的请求。

入口 B（固定缓冲入口 FixedBufferEntry）：
    预分配 [CAP_BATCH, CAP_LEN] / [CAP_BATCH] / [CAP_BATCH, F] 定长缓冲与行级
    presence 位图，把变长行和可选字段填进固定缓冲（不足补 0），按长度排序打包、
    逆置换把输出恢复到原顺序。受容量约束，超长/超批请求带图中约束信息被拒绝。

流式（StreamingInferencer）：在入口 B 之上按 chunk 分块，缓冲跨块复用，
所有分配经 MemoryLedger 预检，确保峰值不越过内存预算。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import onnx
import onnxruntime as ort

from .data import BatchRequest, Row
from .memory import MemoryLedger
from .model_builder import CLASSES
from .specs import AdaptError, ShapeRegistry
from .states import FieldState, classify


class CapacityExceeded(AdaptError):
    """固定缓冲容量不足，区别于图形状约束失败。"""


class ModelSession:
    """onnxruntime 会话封装；可选输入直接通过缺省 feed key 表达。"""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = onnx.load(model_path)
        self.registry = ShapeRegistry.from_model(self.model)
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.output_name = self.session.get_outputs()[0].name

    def run(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        return self.session.run([self.output_name], feeds)[0]


# --------------------------------------------------------------------------- #
# 公共工具
# --------------------------------------------------------------------------- #

def _rows_to_arrays(rows: list[Row], *, max_len: int, ledger: MemoryLedger,
                    purpose: str) -> tuple[np.ndarray, np.ndarray]:
    """把行打包成 token_ids [B,T] 与 lengths [B]（零填充，经账本分配）。"""
    b = len(rows)
    token_key = ledger.allocate(b * max_len * 8, f"{purpose}.token_ids")
    len_key = ledger.allocate(b * 8, f"{purpose}.lengths")
    tokens = np.zeros((b, max_len), dtype=np.int64)
    lengths = np.zeros((b,), dtype=np.int64)
    for i, row in enumerate(rows):
        ids = np.asarray(row.token_ids, dtype=np.int64)
        tokens[i, : ids.shape[0]] = ids
        lengths[i] = ids.shape[0]
    return tokens, lengths, token_key, len_key


def _build_feature_feed(rows: list[Row], feat_spec_dtype: np.dtype,
                        feat_width: int, ledger: MemoryLedger,
                        purpose: str) -> tuple[Optional[np.ndarray], Optional[int], FieldState]:
    """决定 features feed 的形态。返回 (数组或None, 账本key, 字段状态)。

    前置条件：rows 的 features 要么全 None，要么全非 None（由入口检查）。
    """
    b = len(rows)
    if b == 0:
        # 空批：字段存在与否在数值上不可区分，统一传形状 [0, F] 的空张量
        key = ledger.allocate(0, f"{purpose}.features(empty)")
        empty = np.zeros((0, feat_width), dtype=feat_spec_dtype)
        return empty, key, FieldState.EMPTY
    if rows[0].features is None:
        return None, None, FieldState.MISSING
    arrs = [np.asarray(r.features, dtype=feat_spec_dtype) for r in rows]
    state = classify(np.concatenate([a.reshape(-1) for a in arrs]))
    key = ledger.allocate(b * feat_width * feat_spec_dtype.itemsize, f"{purpose}.features")
    stacked = np.stack(arrs, axis=0)
    return stacked, key, state


# --------------------------------------------------------------------------- #
# 入口 A：多张量入口
# --------------------------------------------------------------------------- #

class MultiTensorEntry:
    name = "multi-tensor"

    def __init__(self, model: ModelSession, ledger: MemoryLedger):
        self.model = model
        self.ledger = ledger
        self.reg = model.registry

    def infer(self, request: BatchRequest) -> tuple[np.ndarray, dict]:
        rows = request.rows
        b = len(rows)
        homogeneous = request.is_feature_homogeneous()
        if homogeneous is None:
            present_idx = [i for i, p in enumerate(request.feature_presence()) if p]
            missing_idx = [i for i, p in enumerate(request.feature_presence()) if not p]
            raise AdaptError(
                "E_MIXED_OPTIONAL",
                f"多张量入口的 optional 字段只能整批存在或整批缺失，"
                f"但本批 {b} 行中第 {missing_idx} 行缺失、第 {present_idx} 行存在",
                field="features",
                hint="图中 features 是单个 optional 张量 [B, F]，一次 run 只有 HasElement 真/假两种状态；"
                     "混合存在性请改用固定缓冲入口（行级 presence 位图）",
            )

        max_len = max((len(r.token_ids) for r in rows), default=0)
        tokens, lengths, tk, lk = _rows_to_arrays(rows, max_len=max_len,
                                                   ledger=self.ledger, purpose="A")
        keys = [tk, lk]
        try:
            feat_spec = self.reg.inputs["features"]
            feat_width = feat_spec.shape[1]
            feats, fk, feat_state = _build_feature_feed(
                rows, feat_spec.dtype, feat_width, self.ledger, "A"
            )
            if fk is not None:
                keys.append(fk)

            feeds: dict[str, Optional[np.ndarray]] = {
                "token_ids": tokens,
                "lengths": lengths,
            }
            if feats is not None:
                feeds["features"] = feats
            # 走图中约束校验（缺失字段不进 feed，由 ORT 走 optional 默认分支）
            self.reg.validate_request(feeds)
            probs = self.model.run({k: v for k, v in feeds.items() if v is not None})
            meta = {
                "entry": self.name,
                "batch": b,
                "padded_T": max_len,
                "feature_state": feat_state.value,
                "order": list(range(b)),
            }
            return probs, meta
        finally:
            for k in keys:
                self.ledger.free(k)


# --------------------------------------------------------------------------- #
# 入口 B：固定缓冲入口
# --------------------------------------------------------------------------- #

@dataclass
class FixedBuffers:
    token_ids: np.ndarray   # [CAP_BATCH, CAP_LEN] int64
    lengths: np.ndarray     # [CAP_BATCH] int64
    features: np.ndarray    # [CAP_BATCH, F] float32
    presence: np.ndarray    # [CAP_BATCH] bool，行级 presence 位图
    keys: list


class FixedBufferEntry:
    name = "fixed-buffer"

    def __init__(self, model: ModelSession, ledger: MemoryLedger,
                 cap_batch: int, cap_len: int):
        self.model = model
        self.ledger = ledger
        self.reg = model.registry
        self.cap_batch = int(cap_batch)
        self.cap_len = int(cap_len)
        feat_spec = self.reg.inputs["features"]
        self.feat_width = int(feat_spec.shape[1])
        self.buffers = self._preallocate(feat_spec.dtype)

    def _preallocate(self, feat_dtype: np.dtype) -> FixedBuffers:
        keys = []
        def alloc(nbytes: int, purpose: str):
            key = self.ledger.allocate(nbytes, purpose)
            keys.append(key)
            return key

        alloc(self.cap_batch * self.cap_len * 8, "B.token_ids[CAP_BATCH,CAP_LEN]")
        alloc(self.cap_batch * 8, "B.lengths[CAP_BATCH]")
        alloc(self.cap_batch * self.feat_width * feat_dtype.itemsize, "B.features[CAP_BATCH,F]")
        alloc(self.cap_batch * 1, "B.presence[CAP_BATCH]")
        return FixedBuffers(
            token_ids=np.zeros((self.cap_batch, self.cap_len), dtype=np.int64),
            lengths=np.zeros((self.cap_batch,), dtype=np.int64),
            features=np.zeros((self.cap_batch, self.feat_width), dtype=feat_dtype),
            presence=np.zeros((self.cap_batch,), dtype=bool),
            keys=keys,
        )

    def _check_capacity(self, request: BatchRequest) -> None:
        b = len(request)
        max_len = max(request.lengths(), default=0)
        if b > self.cap_batch:
            raise CapacityExceeded(
                "E_CAP_BATCH",
                f"固定缓冲批容量不足：请求 {b} 行 > CAP_BATCH={self.cap_batch}",
                field="token_ids",
                hint=f"图中 token_ids 形状 {self.reg.inputs['token_ids'].shape_signature()}，"
                     f"本入口把符号轴 B 固定为 {self.cap_batch}",
            )
        if max_len > self.cap_len:
            bad = [i for i, n in enumerate(request.lengths()) if n > self.cap_len]
            raise CapacityExceeded(
                "E_CAP_LEN",
                f"固定缓冲序列容量不足：最大长度 {max_len} > CAP_LEN={self.cap_len}，超长行下标 {bad}",
                field="token_ids",
                hint=f"图中 token_ids 形状 {self.reg.inputs['token_ids'].shape_signature()}，"
                     f"本入口把符号轴 T 固定为 {self.cap_len}；可走多张量入口（动态 T）",
            )

    def infer(self, request: BatchRequest) -> tuple[np.ndarray, dict]:
        self._check_capacity(request)
        rows = request.rows
        b = len(rows)

        # 1) 按长度稳定排序打包，记录逆置换；同长度保持原顺序（stable）
        order = sorted(range(b), key=lambda i: len(rows[i].token_ids))
        inverse = [0] * b
        for packed_pos, original_idx in enumerate(order):
            inverse[original_idx] = packed_pos

        # 2) 复用缓冲，先清零本次使用的前缀视图
        tok_view = self.buffers.token_ids[:b]
        len_view = self.buffers.lengths[:b]
        feat_view = self.buffers.features[:b]
        pres_view = self.buffers.presence[:b]
        tok_view.fill(0)
        len_view.fill(0)
        feat_view.fill(0)
        pres_view.fill(False)

        homogeneous = request.is_feature_homogeneous()
        for packed_pos, original_idx in enumerate(order):
            row = rows[original_idx]
            ids = np.asarray(row.token_ids, dtype=np.int64)
            tok_view[packed_pos, : ids.shape[0]] = ids
            len_view[packed_pos] = ids.shape[0]
            if row.features is not None:
                feat_view[packed_pos] = np.asarray(row.features, dtype=feat_view.dtype)
                pres_view[packed_pos] = True

        # 3) 组装 feed 并走图中约束校验。
        #    optional 张量一次 run 只有整体存在/缺失两种状态，因此混合存在性
        #    按 presence 位图拆成两个子批分别推理，再按排序后位置合并。
        probs_sorted = np.zeros((b, CLASSES), dtype=np.float32) if b else None
        if b == 0:
            feeds = {
                "token_ids": tok_view,
                "lengths": len_view,
                "features": np.zeros((0, self.feat_width), dtype=feat_view.dtype),
            }
            self.reg.validate_request(feeds)
            probs_sorted = self.model.run(feeds)
            feat_state = FieldState.EMPTY
        elif homogeneous is True:
            feeds = {"token_ids": tok_view, "lengths": len_view, "features": feat_view}
            self.reg.validate_request(feeds)
            probs_sorted = self.model.run(feeds)
            feat_state = classify(feat_view)
        elif homogeneous is False:
            feeds = {"token_ids": tok_view, "lengths": len_view}
            self.reg.validate_request(feeds)
            probs_sorted = self.model.run(feeds)
            feat_state = FieldState.MISSING
        else:
            # 混合：presence 位图为 True 的子批喂特征，False 的子批不喂
            present_mask = pres_view
            for present in (True, False):
                sel = np.where(present_mask == present)[0]
                if sel.size == 0:
                    continue
                feeds: dict[str, np.ndarray] = {
                    "token_ids": tok_view[sel],
                    "lengths": len_view[sel],
                }
                if present:
                    feeds["features"] = feat_view[sel]
                self.reg.validate_request(feeds)
                probs_sorted[sel] = self.model.run(feeds)
            feat_state = FieldState.NONZERO  # 批级混合，无单一字段状态

        # 4) 逆置换恢复原顺序
        if b:
            probs = np.empty_like(probs_sorted)
            probs[np.asarray(order, dtype=np.int64)] = probs_sorted
        else:
            probs = probs_sorted
        meta = {
            "entry": self.name,
            "batch": b,
            "padded_T": self.cap_len,
            "feature_state": feat_state.value,
            "order": order,
            "inverse": inverse,
            "mixed_presence": homogeneous is None,
            "presence": pres_view.copy().tolist(),
        }
        return probs, meta


# --------------------------------------------------------------------------- #
# 流式预处理：分块 + 缓冲复用 + 预算硬约束
# --------------------------------------------------------------------------- #

@dataclass
class StreamResult:
    probs: np.ndarray
    chunk_reports: list
    peak_bytes: int
    budget: int


class StreamingInferencer:
    """把行迭代器按 chunk 切分，逐块走固定缓冲入口。

    缓冲区只分配一次并跨块复用；输出累积区按总行数一次性预分配。
    任何分配超过 ledger 预算都会在实际分配前被 MemoryBudgetExceeded 拒绝。
    """

    def __init__(self, entry: FixedBufferEntry, ledger: MemoryLedger):
        self.entry = entry
        self.ledger = ledger

    def run_stream(self, row_iter: Iterator[Row], total_rows: int,
                   out_dim: int) -> StreamResult:
        reports = []
        out_key = self.ledger.allocate(
            total_rows * out_dim * 4, "stream.output[total,classes]"
        )
        outputs = np.zeros((total_rows, out_dim), dtype=np.float32)
        try:
            cursor = 0
            chunk_id = 0
            while True:
                chunk = []
                for _ in range(self.entry.cap_batch):
                    try:
                        chunk.append(next(row_iter))
                    except StopIteration:
                        break
                if not chunk:
                    break
                chunk_id += 1
                before = self.ledger.used
                probs, meta = self.entry.infer(BatchRequest(chunk))
                outputs[cursor: cursor + len(chunk)] = probs
                reports.append({
                    "chunk": chunk_id,
                    "rows": len(chunk),
                    "ledger_used_during_infer": before,
                    "peak": self.ledger.peak,
                    "max_row_len": max((len(r.token_ids) for r in chunk), default=0),
                    "order": meta["order"],
                })
                cursor += len(chunk)
                if len(chunk) < self.entry.cap_batch:
                    break
            return StreamResult(
                probs=outputs,
                chunk_reports=reports,
                peak_bytes=self.ledger.peak,
                budget=self.ledger.budget,
            )
        finally:
            self.ledger.free(out_key)


def naive_materialize_peak(model: ModelSession, rows: list[Row]) -> int:
    """对照：一次性物化整个输入所需的适配层字节数（不分块、不复用）。"""
    b = len(rows)
    t = max((len(r.token_ids) for r in rows), default=0)
    f = int(model.registry.inputs["features"].shape[1])
    return b * t * 8 + b * 8 + b * f * 4 + b * 1
