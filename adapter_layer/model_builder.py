"""构建一个真实可执行的小 ONNX 模型，供两套推理入口共用。

模型结构（序列分类器，3 类输出）：

    token_ids [B, T] int64      lengths [B] int64      features? [B, F] float32（可选）
        |                           |                          |
     Gather(嵌入表)            构造掩码                     OptionalHasElement
        |                        |                            |
   掩码均值池化（有效 token） <----+                        If 分支
        |                                                 /        \
        +-----------------------> 合并 F 维 <------ 全零填充 / 真实特征
                     |
                   Gemm + ReLU -> Gemm -> Softmax -> probs [B, 3]

关键点：features 是 ONNX optional 输入。
- 字段缺失：OptionalHasElement 为假，走 else 全零分支；
- 全零张量：字段存在且数值全 0，走 then 真实分支，数值上等价于纯 bias。
  二者输出相同，但走的图分支不同，适配层必须区分这两种状态并分别说明。
"""

from __future__ import annotations

import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

VOCAB = 8          # token 词表大小（id: 0..7）
EMBED = 5          # 嵌入维度
FEATURES_DIM = 4   # 可选特征宽度 F（图内静态维度）
CLASSES = 3        # 输出类别数
OPSET = 18
IR_VERSION = 9


def _init(name: str, array: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(array.astype(np.float32), name=name)


def _const_i64(name: str, value, shape) -> onnx.TensorProto:
    flat = [value] if shape == [] else list(value)
    return helper.make_tensor(name, TensorProto.INT64, shape, flat)


def _const_f32(name: str, value, shape) -> onnx.TensorProto:
    flat = [value] if shape == [] else list(value)
    return helper.make_tensor(name, TensorProto.FLOAT, shape, flat)


def build_model() -> onnx.ModelProto:
    rng = np.random.default_rng(seed=20261203)
    embed_init = rng.normal(0.0, 0.5, size=(VOCAB, EMBED)).astype(np.float32)
    # 填充 id=0 的嵌入行强制全零：掩码外的填充 token 对池化无任何数值贡献，
    # 保证同一行单独跑（T=行长）与批内跑（T=批内最大行长）结果严格一致
    embed_init[0] = 0.0
    w1 = rng.normal(0.0, 0.4, size=(EMBED + FEATURES_DIM, EMBED)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(EMBED,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.4, size=(EMBED, CLASSES)).astype(np.float32)
    b2 = rng.normal(0.0, 0.1, size=(CLASSES,)).astype(np.float32)

    # --- 输入：两个必填命名张量 + 一个 optional 命名张量 ---
    token_ids = helper.make_tensor_value_info("token_ids", TensorProto.INT64, ["B", "T"])
    lengths = helper.make_tensor_value_info("lengths", TensorProto.INT64, ["B"])
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["B", FEATURES_DIM])
    # 标记 features 为 optional：type.optional_type.elem_type
    features.type.optional_type.elem_type.CopyFrom(
        helper.make_tensor_type_proto(TensorProto.FLOAT, ["B", FEATURES_DIM])
    )
    probs = helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["B", CLASSES])

    # 命名常量（initializer），节点里按名字引用
    c_ax1 = _const_i64("c_ax1", 1, [])
    c_ax0 = _const_i64("c_ax0", 0, [])
    c_unsq1 = _const_i64("c_unsq1", [1], [1])
    c_unsq_last = _const_i64("c_unsq_last", [-1], [1])
    c_reduce_ax = _const_i64("c_reduce_ax", [1], [1])
    c_clip_lo = _const_f32("c_clip_lo", 1.0, [])
    c_clip_hi = _const_f32("c_clip_hi", 1e9, [])
    c_r_start = _const_f32("c_r_start", 0.0, [])
    c_r_delta = _const_f32("c_r_delta", 1.0, [])
    c_feat_f = _const_i64("c_feat_f", [FEATURES_DIM], [1])

    nodes: list[onnx.NodeProto] = []

    # 1) token 嵌入：[B,T] -> [B,T,E]
    nodes.append(helper.make_node("Gather", ["embed_tbl", "token_ids"], ["emb"], axis=0))

    # 2) 用 lengths 构造有效 token 掩码 mask_f [B,T]：arange(T) < lengths[:, None]
    nodes.append(helper.make_node("Shape", ["token_ids"], ["x_shape"]))
    nodes.append(helper.make_node("Gather", ["x_shape", "c_ax1"], ["t_dim"]))
    nodes.append(helper.make_node("Cast", ["t_dim"], ["t_dim_f"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Range", ["c_r_start", "t_dim_f", "c_r_delta"], ["arange_f"]))
    nodes.append(helper.make_node("Cast", ["arange_f"], ["arange_i"], to=TensorProto.INT64))
    nodes.append(helper.make_node("Unsqueeze", ["lengths", "c_unsq1"], ["lengths_col"]))
    nodes.append(helper.make_node("Less", ["arange_i", "lengths_col"], ["mask_bool"]))
    nodes.append(helper.make_node("Cast", ["mask_bool"], ["mask_f"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Unsqueeze", ["mask_f", "c_unsq_last"], ["mask_f3"]))  # [B,T,1]

    # 3) 掩码均值池化 -> pooled [B,E]；有效长度下限裁剪为 1，避免除零（空行/空批保护）
    nodes.append(helper.make_node("ReduceSum", ["mask_f", "c_reduce_ax"], keepdims=0, outputs=["valid_cnt"]))
    nodes.append(helper.make_node("Clip", ["valid_cnt", "c_clip_lo", "c_clip_hi"], ["safe_cnt"]))
    nodes.append(helper.make_node("Mul", ["emb", "mask_f3"], ["emb_masked"]))
    nodes.append(helper.make_node("ReduceSum", ["emb_masked", "c_reduce_ax"], keepdims=0, outputs=["sum_emb"]))
    nodes.append(helper.make_node("Unsqueeze", ["safe_cnt", "c_unsq1"], ["safe_cnt_col"]))
    nodes.append(helper.make_node("Div", ["sum_emb", "safe_cnt_col"], ["pooled"]))

    # 4) optional 特征：缺失 -> 全零 [B,F]；存在 -> OptionalGetElement
    nodes.append(helper.make_node("OptionalHasElement", ["features"], ["has_feat"]))
    nodes.append(helper.make_node("Shape", ["token_ids"], ["x_shape2"]))
    nodes.append(helper.make_node("Gather", ["x_shape2", "c_ax0"], ["b_dim"]))
    else_nodes = [
        # 标量 B -> [B]，与常量 [F] 拼成目标形状 [B,F]，直接构造全零
        helper.make_node("Reshape", ["b_dim", "c_unsq1"], ["b_dim_1d"]),
        helper.make_node("Concat", ["b_dim_1d", "c_feat_f"], axis=0, outputs=["bf_shape"]),
        helper.make_node(
            "ConstantOfShape", ["bf_shape"], ["feat_out"],
            value=helper.make_tensor("v_zero_else", TensorProto.FLOAT, [1], [0.0]),
        ),
    ]
    nodes.append(
        helper.make_node(
            "If",
            ["has_feat"],
            ["feat_out"],
            then_branch=helper.make_graph(
                [helper.make_node("OptionalGetElement", ["features"], ["feat_out"])],
                "then_get",
                [],
                [helper.make_tensor_value_info("feat_out", TensorProto.FLOAT, ["B", FEATURES_DIM])],
            ),
            else_branch=helper.make_graph(
                else_nodes,
                "else_zeros",
                [],
                [helper.make_tensor_value_info("feat_out", TensorProto.FLOAT, ["B", FEATURES_DIM])],
            ),
        )
    )

    # 5) 拼接、两层 MLP、Softmax
    nodes.append(helper.make_node("Concat", ["pooled", "feat_out"], axis=1, outputs=["merged"]))
    nodes.append(helper.make_node("Gemm", ["merged", "w1", "b1"], ["hidden"]))
    nodes.append(helper.make_node("Relu", ["hidden"], ["hidden_r"]))
    nodes.append(helper.make_node("Gemm", ["hidden_r", "w2", "b2"], ["logits"]))
    nodes.append(helper.make_node("Softmax", ["logits"], ["probs"], axis=1))

    graph = helper.make_graph(
        nodes,
        "tiny_seq_cls",
        [token_ids, lengths, features],
        [probs],
        initializer=[
            _init("embed_tbl", embed_init),
            _init("w1", w1),
            _init("b1", b1),
            _init("w2", w2),
            _init("b2", b2),
            c_ax1, c_ax0, c_unsq1, c_unsq_last, c_reduce_ax,
            c_clip_lo, c_clip_hi, c_r_start, c_r_delta, c_feat_f,
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION)
    model.producer_name = "adapter-layer-demo"
    # 形状推断：让中间 ValueInfo 也带上完整形状约束，适配层直接读取
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model


def default_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "models", "tiny_seq_cls.onnx")


def save_model(path: str | None = None) -> str:
    path = path or default_model_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    onnx.save(build_model(), path)
    return path


if __name__ == "__main__":
    p = save_model()
    print("saved:", os.path.abspath(p))
