"""内存账本：所有适配层分配都经它登记，分配前预检预算。

numpy 的分配不经过 tracemalloc，因此用显式账本跟踪适配层自身的缓冲区
（模型权重由 onnxruntime 持有，不在本账本范围内）。预算不足时抛出
MemoryBudgetExceeded，且不实际分配，保证流式预处理不会越过内存限制。
"""

from __future__ import annotations


class MemoryBudgetExceeded(RuntimeError):
    def __init__(self, need: int, budget: int, current: int, purpose: str):
        super().__init__(
            f"内存预算不足：{purpose} 需要 {need} 字节，当前已用 {current} 字节，"
            f"预算 {budget} 字节（缺口 {current + need - budget} 字节）"
        )
        self.need = need
        self.budget = budget
        self.current = current
        self.purpose = purpose


class MemoryLedger:
    def __init__(self, budget_bytes: int):
        if budget_bytes < 0:
            raise ValueError("预算不能为负")
        self.budget = int(budget_bytes)
        self.used = 0
        self.peak = 0
        self._allocations: dict[int, int] = {}

    def allocate(self, nbytes: int, purpose: str = "") -> int:
        """登记一块分配；超预算直接拒绝（不产生实际分配）。返回登记 id。"""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("分配大小不能为负")
        if self.used + nbytes > self.budget:
            raise MemoryBudgetExceeded(nbytes, self.budget, self.used, purpose or "未命名缓冲区")
        token = (id(self), len(self._allocations) + 1)
        key = token[1]
        self._allocations[key] = nbytes
        self.used += nbytes
        self.peak = max(self.peak, self.used)
        return key

    def free(self, key: int) -> None:
        nbytes = self._allocations.pop(key)
        self.used -= nbytes

    def check(self, nbytes: int, purpose: str = "") -> None:
        """只预检不登记。"""
        if self.used + int(nbytes) > self.budget:
            raise MemoryBudgetExceeded(int(nbytes), self.budget, self.used, purpose or "未命名缓冲区")

    def snapshot(self) -> dict:
        return {"budget": self.budget, "used": self.used, "peak": self.peak,
                "slack": self.budget - self.used}

    def __repr__(self) -> str:
        return f"MemoryLedger(budget={self.budget}, used={self.used}, peak={self.peak})"
