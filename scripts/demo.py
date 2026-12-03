"""端到端演示：同一模型、两套入口、三态区分、顺序恢复、失败说明、流式内存边界。

运行：.venv/bin/python -I scripts/demo.py
"""

from __future__ import annotations

import os
import sys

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

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "models", "tiny_seq_cls.onnx")
CAP_BATCH, CAP_LEN = 8, 16


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    save_model(MODEL)
    session = ModelSession(os.path.abspath(MODEL))
    print(session.registry.describe())

    entry_a = MultiTensorEntry(session, MemoryLedger(10**9))
    entry_b = FixedBufferEntry(session, MemoryLedger(10**9), CAP_BATCH, CAP_LEN)

    # 1) 三态区分 -------------------------------------------------------------
    section("1. 字段三态（缺失 / 空张量 / 全零张量）+ 非零对照")
    samples = {
        "缺失 None": None,
        "空张量 [0,4]": np.zeros((0, 4), np.float32),
        "全零 [2,4]": np.zeros((2, 4), np.float32),
        "非零 [2,4]": np.array([[0.0, 1.0, 0.0, 0.0]], np.float32),
    }
    for name, val in samples.items():
        st = classify(val)
        print(f"  {name:14s} -> {st.value:8s}（{st.cn}）")

    tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int64)
    lengths = np.array([3, 2], dtype=np.int64)
    p_missing = session.run({"token_ids": tokens, "lengths": lengths})
    p_zero = session.run({"token_ids": tokens, "lengths": lengths,
                          "features": np.zeros((2, 4), np.float32)})
    p_nonzero = session.run({"token_ids": tokens, "lengths": lengths,
                             "features": np.array([[1, 0, 0, 0], [0, 0, 0, 2]], np.float32)})
    print(f"  缺失走 If-else 分支、全零走 If-then 分支；输出数值相等: {np.allclose(p_missing, p_zero)}")
    print(f"  非零特征改变输出: {not np.allclose(p_zero, p_nonzero)}")

    # 空张量经两个入口：空批 B=0
    pe_a, me_a = entry_a.infer(BatchRequest([]))
    pe_b, me_b = entry_b.infer(BatchRequest([]))
    print(f"  空批（空张量）经两入口: shape={pe_a.shape}/{pe_b.shape}，"
          f"状态={me_a['feature_state']}，结果一致: {np.array_equal(pe_a, pe_b)}")

    # 2) 两入口同一结果 -------------------------------------------------------
    section("2. 两种入口得到同一结果的输入（同构批，含批内不同长度）")
    shared = BatchRequest([
        Row([1, 2, 3, 4, 5], np.array([0.1, 0.2, 0.3, 0.4], np.float32)),
        Row([6, 7], np.zeros(4, np.float32)),                 # 全零特征行
        Row([3, 1, 4, 2], np.array([0.9, 0.1, 0.2, 0.3], np.float32)),
        Row([7], np.array([1.0, 0.0, 0.0, 0.0], np.float32)),
    ])
    pa, meta_a = entry_a.infer(shared)
    pb, meta_b = entry_b.infer(shared)
    print(f"  各行长度: {shared.lengths()}（批内长度不同）")
    print(f"  固定缓冲按长度排序 order={meta_b['order']}，逆置换 inverse={meta_b['inverse']}")
    print(f"  两入口逐元素严格相等: {np.array_equal(pa, pb)}（最大差异 {np.abs(pa - pb).max():.1e}）")
    print(f"  特征状态: A={meta_a['feature_state']}  B={meta_b['feature_state']}")

    # 3) 只能走其中一路的输入 -------------------------------------------------
    section("3. 只能走其中一路的输入")
    mixed = BatchRequest([
        Row([1, 2, 3, 4, 5], np.array([0.1, 0.2, 0.3, 0.4], np.float32)),
        Row([6, 7]),                                        # 该行字段缺失
        Row([3, 1, 4, 2], np.array([0.9, 0.1, 0.2, 0.3], np.float32)),
        Row([7]),                                           # 该行字段缺失
    ])
    print("  3a. 混合存在性批（行级 presence 位图）")
    try:
        entry_a.infer(mixed)
    except AdaptError as e:
        for line in e.explain().splitlines():
            print("    " + line)
    pm, meta_m = entry_b.infer(mixed)
    print(f"    固定缓冲入口接受，按 presence 拆两个子批推理；presence(排序后)={meta_m['presence']}")
    # 逐行交叉验证顺序恢复
    ref = np.zeros_like(pm)
    for i, row in enumerate(mixed.rows):
        ref[i] = entry_a.infer(BatchRequest([row]))[0][0]
    print(f"    与多张量入口逐行结果一致（验证顺序恢复）: {np.allclose(pm, ref, atol=1e-7)}")

    print("\n  3b. 超长序列（长度超过固定缓冲 CAP_LEN）")
    long_req = BatchRequest([Row(list(range(1, 8)) * 4)])  # 长度 28
    pl, _ = entry_a.infer(long_req)
    print(f"    多张量入口（动态 T）成功，输出 shape={pl.shape}")
    try:
        entry_b.infer(long_req)
    except CapacityExceeded as e:
        for line in e.explain().splitlines():
            print("    " + line)

    # 4) 图形状约束驱动的失败说明 ---------------------------------------------
    section("4. 利用图中形状约束生成适配失败说明（节选）")
    cases = [
        ("dtype 不符", lambda: session.registry.validate_request({
            "token_ids": np.zeros((2, 3), np.int32), "lengths": np.zeros(2, np.int64)})),
        ("静态维度 F 不符", lambda: session.registry.validate_request({
            "token_ids": np.zeros((2, 3), np.int64), "lengths": np.zeros(2, np.int64),
            "features": np.zeros((2, 3), np.float32)})),
        ("符号轴 B 冲突", lambda: session.registry.validate_request({
            "token_ids": np.zeros((2, 3), np.int64), "lengths": np.zeros(3, np.int64)})),
        ("token id 越界", lambda: session.registry.validate_request({
            "token_ids": np.array([[1, 9]], np.int64), "lengths": np.array([2], np.int64)})),
    ]
    for title, fn in cases:
        try:
            fn()
        except AdaptError as e:
            print(f"  [{title}] {e.code}")
            print("    " + e.message)
            print("    " + e.hint)

    # 5) 流式预处理内存边界 ---------------------------------------------------
    section("5. 流式预处理不越过内存限制")
    rng = np.random.default_rng(7)
    n, cap_b, cap_l = 1000, 32, 12

    def row_iter():
        for i in range(n):
            length = int(rng.integers(1, cap_l + 1))
            toks = rng.integers(1, 8, size=length).tolist()
            kind = i % 3
            if kind == 0:
                yield Row(toks)
            elif kind == 1:
                yield Row(toks, np.zeros(4, np.float32))
            else:
                yield Row(toks, rng.normal(size=4).astype(np.float32))

    rows = list(row_iter())
    buf_bytes = cap_b * cap_l * 8 + cap_b * 8 + cap_b * 4 * 4 + cap_b
    out_bytes = n * CLASSES * 4
    budget = buf_bytes + out_bytes + 64
    ledger = MemoryLedger(budget)
    entry = FixedBufferEntry(session, ledger, cap_b, cap_l)
    result = StreamingInferencer(entry, ledger).run_stream(iter(rows), n, CLASSES)
    naive = naive_materialize_peak(session, rows)
    print(f"  总行数 {n}，分块容量 {cap_b}，共 {len(result.chunk_reports)} 块（缓冲跨块复用）")
    print(f"  账本预算 {budget:>7d} B | 实际峰值 {result.peak_bytes:>7d} B | 未越界: {result.peak_bytes <= budget}")
    print(f"  一次性物化需 {naive:>7d} B | 流式节省 {1 - result.peak_bytes / naive:.1%}")

    # 正确性：与多张量入口分段结果对照
    ref2 = np.zeros((n, CLASSES), np.float32)
    i = 0
    while i < n:
        j = i
        present = rows[i].features is not None
        while j < n and (rows[j].features is not None) == present:
            j += 1
        ref2[i:j] = entry_a.infer(BatchRequest(rows[i:j]))[0]
        i = j
    print(f"  流式输出与多张量入口一致: {np.allclose(result.probs, ref2, atol=1e-7)}")

    print("\n  紧预算实验（预算不足以容纳完整输出区）:")
    tight = MemoryLedger(buf_bytes + out_bytes // 2)
    try:
        FixedBufferEntry(session, tight, cap_b, cap_l)
        StreamingInferencer(entry, tight).run_stream(row_iter(), n, CLASSES)
    except MemoryBudgetExceeded as e:
        print(f"    {e}")
        print(f"    拒绝时实际占用 {e.current} B ≤ 预算 {e.budget} B：分配前拦截，无越界")


if __name__ == "__main__":
    main()
