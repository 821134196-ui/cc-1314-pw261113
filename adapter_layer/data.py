"""适配层输入的数据结构：Row（一行）与 BatchRequest（一个请求）。

一行里 features 用 None 表示"该字段缺失"（MISSING）；
空列表/空数组表示 EMPTY；全 0 数组表示 ZERO。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .states import FieldState, classify


@dataclass
class Row:
    token_ids: list[int]
    features: Optional[np.ndarray] = None  # shape [F]，None = 字段缺失

    def feature_state(self) -> FieldState:
        return classify(self.features)


@dataclass
class BatchRequest:
    rows: list[Row] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def lengths(self) -> list[int]:
        return [len(r.token_ids) for r in self.rows]

    def feature_presence(self) -> list[bool]:
        """每行 features 是否存在（非 None）。"""
        return [r.features is not None for r in self.rows]

    def is_feature_homogeneous(self) -> Optional[bool]:
        """全存在 -> True；全缺失 -> False；混合 -> None。"""
        present = self.feature_presence()
        if all(present):
            return True
        if not any(present):
            return False
        return None
