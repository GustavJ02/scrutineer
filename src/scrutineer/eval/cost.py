"""Run-level token/cost accounting with an optional spend cap. Tokens are the primary cost metric; dollars are
derived from the (possibly unverified) prices in the model config."""

from __future__ import annotations

import threading

from ..llm.base import Pricing, Usage


class BudgetExceeded(RuntimeError):
    pass


class CostTracker:
    def __init__(self, pricing: Pricing, budget_usd: float | None = None) -> None:
        self.pricing, self.budget_usd = pricing, budget_usd
        self.usage = Usage()
        self._lock = threading.Lock()

    def add(self, usage: Usage) -> None:
        with self._lock:
            self.usage.add(usage)

    @property
    def cost_usd(self) -> float:
        return self.usage.cost_usd(self.pricing)

    def check(self) -> None:
        if self.budget_usd is not None and self.cost_usd >= self.budget_usd:
            raise BudgetExceeded(f"spent ${self.cost_usd:.2f} >= budget ${self.budget_usd:.2f}")
