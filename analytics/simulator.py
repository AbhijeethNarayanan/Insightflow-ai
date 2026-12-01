"""Deterministic accounting what-if simulator for InsightFlow AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class WhatIfScenarioResult:
    """Transparent baseline vs. simulated financial comparison."""

    baseline_revenue: float
    simulated_revenue: float
    revenue_delta: float
    revenue_delta_pct: float
    baseline_profit: float
    simulated_profit: float
    profit_delta: float
    baseline_margin_pct: float
    simulated_margin_pct: float
    assumptions: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "baseline_revenue": self.baseline_revenue,
            "simulated_revenue": self.simulated_revenue,
            "revenue_delta": self.revenue_delta,
            "revenue_delta_pct": self.revenue_delta_pct,
            "baseline_profit": self.baseline_profit,
            "simulated_profit": self.simulated_profit,
            "profit_delta": self.profit_delta,
            "baseline_margin_pct": self.baseline_margin_pct,
            "simulated_margin_pct": self.simulated_margin_pct,
            "assumptions": self.assumptions,
        }


def run_accounting_what_if(
    baseline_revenue: float,
    baseline_profit: float,
    price_change_pct: float = 0.0,
    volume_change_pct: float = 0.0,
    cost_change_pct: float = 0.0,
) -> WhatIfScenarioResult:
    """Compute exact accounting impact of price, volume, and cost percentage changes."""
    baseline_cost = max(baseline_revenue - baseline_profit, 0.0)

    sim_revenue = baseline_revenue * (1.0 + price_change_pct / 100.0) * (1.0 + volume_change_pct / 100.0)
    sim_cost = baseline_cost * (1.0 + cost_change_pct / 100.0) * (1.0 + volume_change_pct / 100.0)
    sim_profit = sim_revenue - sim_cost

    rev_delta = sim_revenue - baseline_revenue
    rev_delta_pct = (rev_delta / baseline_revenue * 100.0) if baseline_revenue != 0 else 0.0
    prof_delta = sim_profit - baseline_profit

    base_margin = (baseline_profit / baseline_revenue * 100.0) if baseline_revenue != 0 else 0.0
    sim_margin = (sim_profit / sim_revenue * 100.0) if sim_revenue != 0 else 0.0

    assumptions = (
        f"Deterministic accounting model: Price {price_change_pct:+.1f}%, "
        f"Volume {volume_change_pct:+.1f}%, Unit Cost {cost_change_pct:+.1f}%. "
        "Assumes implied baseline cost = Revenue - Profit and scales variable cost linearly with volume."
    )

    return WhatIfScenarioResult(
        baseline_revenue=round(baseline_revenue, 2),
        simulated_revenue=round(sim_revenue, 2),
        revenue_delta=round(rev_delta, 2),
        revenue_delta_pct=round(rev_delta_pct, 2),
        baseline_profit=round(baseline_profit, 2),
        simulated_profit=round(sim_profit, 2),
        profit_delta=round(prof_delta, 2),
        baseline_margin_pct=round(base_margin, 2),
        simulated_margin_pct=round(sim_margin, 2),
        assumptions=assumptions,
    )
