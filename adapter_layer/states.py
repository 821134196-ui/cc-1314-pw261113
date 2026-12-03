"""字段状态三分类：缺失、空张量、全零张量、非零张量。

这三者在很多推理框架里会被混为一谈（例如 protobuf 的 absent 与 empty 默认值），
适配层必须显式区分：

- MISSING  字段根本没有提供（对应 ONNX optional 输入不喂值）
- EMPTY    字段提供了，但张量元素数为 0（shape 中含 0 维）
- ZERO     字段提供了、元素数 > 0，但所有元素都等于 0
- NONZERO  字段提供了且至少一个元素非 0
"""

from __future__ import annotations

import enum
from typing import Optional

import numpy as np


class FieldState(enum.Enum):
    MISSING = "missing"
    EMPTY = "empty"
    ZERO = "zero"
    NONZERO = "nonzero"

    @property
    def cn(self) -> str:
        return {
            FieldState.MISSING: "字段缺失",
            FieldState.EMPTY: "空张量（含 0 长度维度）",
            FieldState.ZERO: "全零张量（元素数>0 但全为 0）",
            FieldState.NONZERO: "非零张量",
        }[self]


def classify(value: Optional[np.ndarray]) -> FieldState:
    """对可选字段的取值做四态分类。None 表示字段缺失。"""
    if value is None:
        return FieldState.MISSING
    if not isinstance(value, np.ndarray):
        raise TypeError(f"期望 numpy.ndarray 或 None，得到 {type(value).__name__}")
    if value.size == 0:
        return FieldState.EMPTY
    if np.count_nonzero(value) == 0:
        return FieldState.ZERO
    return FieldState.NONZERO
