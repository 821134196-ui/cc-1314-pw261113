"""从 ONNX 图提取形状约束，并据此生成适配失败说明。

约束来源（全部来自模型图本身，不硬编码业务数字）：
1. 每个输入 ValueInfo 的 elem_type / rank / 静态 dim_value / 符号 dim_param；
2. 同名符号轴（如 B）在多个输入之间必须相等的绑定关系；
3. initializer 的形状（如嵌入表 [VOCAB, E]）推出的取值域约束：
   token_ids 的合法 id 范围、lengths 与 T 的关系 0 <= L <= T。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto

_NP_DTYPE = {
    TensorProto.FLOAT: np.dtype("float32"),
    TensorProto.DOUBLE: np.dtype("float64"),
    TensorProto.INT64: np.dtype("int64"),
    TensorProto.INT32: np.dtype("int32"),
}
_DTYPE_NAME = {k: str(v) for k, v in _NP_DTYPE.items()}


class AdaptError(ValueError):
    """适配失败。code 供程序判定，message 是面向人的中文说明（含图中约束）。"""

    def __init__(self, code: str, message: str, *, field: Optional[str] = None,
                 hint: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field
        self.hint = hint

    def explain(self) -> str:
        loc = f"[字段 {self.field}] " if self.field else ""
        lines = [f"{loc}{self.message}"]
        if self.hint:
            lines.append(f"  图中约束：{self.hint}")
        lines.append(f"  错误码：{self.code}")
        return "\n".join(lines)


@dataclass
class InputSpec:
    name: str
    elem_type: int
    shape: tuple  # int=静态维度, str=符号维度, None=未知维度
    optional: bool

    @property
    def dtype(self) -> np.dtype:
        return _NP_DTYPE[self.elem_type]

    def shape_signature(self) -> str:
        parts = []
        for d in self.shape:
            if isinstance(d, int):
                parts.append(str(d))
            elif isinstance(d, str):
                parts.append(d)
            else:
                parts.append("?")
        return f"{_DTYPE_NAME[self.elem_type]}[{', '.join(parts)}]" + ("（optional）" if self.optional else "")


@dataclass
class ShapeRegistry:
    inputs: dict[str, InputSpec]
    initializer_shapes: dict[str, tuple] = field(default_factory=dict)

    @classmethod
    def from_model(cls, model: onnx.ModelProto) -> "ShapeRegistry":
        inputs: dict[str, InputSpec] = {}
        for vi in model.graph.input:
            optional = vi.type.HasField("optional_type")
            tt = vi.type.optional_type.elem_type.tensor_type if optional else vi.type.tensor_type
            dims = []
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(int(d.dim_value))
                elif d.HasField("dim_param") and d.dim_param:
                    dims.append(d.dim_param)
                else:
                    dims.append(None)
            inputs[vi.name] = InputSpec(
                name=vi.name, elem_type=tt.elem_type, shape=tuple(dims), optional=optional
            )
        init_shapes = {
            init.name: tuple(d for d in numpy_dims(init))
            for init in model.graph.initializer
        }
        return cls(inputs=inputs, initializer_shapes=init_shapes)

    def describe(self) -> str:
        lines = ["从模型图提取的输入约束："]
        for spec in self.inputs.values():
            lines.append(f"  - {spec.name}: {spec.shape_signature()}")
        return "\n".join(lines)

    # ---- 单字段校验 -------------------------------------------------------

    def validate_field(self, name: str, value: Optional[np.ndarray]) -> None:
        if name not in self.inputs:
            raise AdaptError("E_UNKNOWN_FIELD", f"模型图中不存在输入字段 {name!r}",
                             field=name, hint="可用字段：" + "、".join(self.inputs))
        spec = self.inputs[name]
        if value is None:
            if not spec.optional:
                raise AdaptError(
                    "E_REQUIRED_MISSING",
                    f"必填字段 {name!r} 缺失（不允许为 None）",
                    field=name, hint=f"{name}: {spec.shape_signature()}",
                )
            return
        if not isinstance(value, np.ndarray):
            raise AdaptError("E_NOT_TENSOR", f"字段 {name!r} 需要 numpy.ndarray，得到 {type(value).__name__}",
                             field=name, hint=spec.shape_signature())
        if value.dtype != spec.dtype:
            raise AdaptError(
                "E_DTYPE",
                f"字段 {name!r} 数据类型为 {value.dtype}，与图中 {spec.dtype} 不兼容",
                field=name, hint=spec.shape_signature(),
            )
        if value.ndim != len(spec.shape):
            raise AdaptError(
                "E_RANK",
                f"字段 {name!r} 秩为 {value.ndim}，图中要求秩 {len(spec.shape)}（实际形状 {tuple(value.shape)}）",
                field=name, hint=spec.shape_signature(),
            )
        for axis, (actual, expected) in enumerate(zip(value.shape, spec.shape)):
            if isinstance(expected, int) and actual != expected:
                raise AdaptError(
                    "E_DIM_STATIC",
                    f"字段 {name!r} 第 {axis} 轴长度为 {actual}，图中该轴为静态维度 {expected}",
                    field=name, hint=spec.shape_signature(),
                )

    # ---- 跨字段符号轴绑定 --------------------------------------------------

    def validate_bindings(self, feeds: dict[str, np.ndarray]) -> None:
        """校验同一符号轴（如 B）在所有出现的输入上取值一致。"""
        symbols: dict[str, tuple[str, int]] = {}
        for name, arr in feeds.items():
            spec = self.inputs[name]
            for axis, dim in enumerate(spec.shape):
                if isinstance(dim, str):
                    actual = arr.shape[axis]
                    if dim in symbols:
                        prev_name, prev_val = symbols[dim]
                        if prev_val != actual:
                            raise AdaptError(
                                "E_SYMBOL_BIND",
                                f"符号轴 {dim!r} 取值冲突：{prev_name} 上为 {prev_val}，"
                                f"{name} 第 {axis} 轴上为 {actual}",
                                field=name,
                                hint=f"{prev_name} 与 {name} 共享符号轴 {dim}，必须相等",
                            )
                    else:
                        symbols[dim] = (name, actual)

    # ---- 由图推导出的值域约束 ---------------------------------------------

    def validate_values(self, feeds: dict[str, np.ndarray]) -> None:
        if "token_ids" in feeds and "embed_tbl" in self.initializer_shapes:
            vocab = self.initializer_shapes["embed_tbl"][0]
            ids = feeds["token_ids"]
            if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= vocab):
                raise AdaptError(
                    "E_ID_RANGE",
                    f"token_ids 取值越界：最小 {int(ids.min())}，最大 {int(ids.max())}，"
                    f"嵌入表 Gather 要求 id ∈ [0, {vocab - 1}]",
                    field="token_ids",
                    hint=f"initializer embed_tbl 形状 {self.initializer_shapes['embed_tbl']}，第 0 维即词表大小",
                )
        if "lengths" in feeds and "token_ids" in feeds:
            t = feeds["token_ids"].shape[1]
            lengths = feeds["lengths"]
            if lengths.size and (int(lengths.min()) < 0 or int(lengths.max()) > t):
                raise AdaptError(
                    "E_LENGTH_RANGE",
                    f"lengths 取值越界：最小 {int(lengths.min())}，最大 {int(lengths.max())}，"
                    f"掩码 arange(T) < lengths 要求每行 0 ≤ length ≤ T={t}",
                    field="lengths",
                    hint=f"lengths 形状 [B]，token_ids 形状 [B, T={t}]",
                )

    def validate_request(self, feeds: dict[str, Optional[np.ndarray]]) -> None:
        """完整校验一组输入 feed。"""
        for name in self.inputs:
            self.validate_field(name, feeds.get(name))
        present = {k: v for k, v in feeds.items() if v is not None}
        self.validate_bindings(present)
        self.validate_values(present)


def numpy_dims(init: onnx.TensorProto) -> tuple:
    # 优先用显式 dims（对外部数据/原始字节同样有效）
    if init.dims:
        return tuple(int(d) for d in init.dims)
    arr = onnx.numpy_helper.to_array(init)
    return tuple(arr.shape)
