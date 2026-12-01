"""Business Semantic Layer for InsightFlow AI.

Maps arbitrary uploaded columns to canonical business roles (revenue, profit,
cost, discount, quantity, date, category, region, product, customer, order_id),
supports custom metric definitions, and detects ambiguous business questions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

ROLE_PATTERNS: Dict[str, List[str]] = {
    "revenue": ["revenue", "sales", "total_sales", "net_sales", "gross_sales", "mrr", "amount", "turnover"],
    "profit": ["profit", "net_profit", "gross_profit", "earnings", "net_income"],
    "cost": ["cost", "cogs", "expense", "unit_cost", "total_cost"],
    "discount": ["discount", "discount_pct", "promo", "rebate"],
    "quantity": ["quantity", "qty", "units", "units_sold", "volume", "seats"],
    "date": ["order_date", "date", "transaction_date", "invoice_date", "month", "created_at", "ship_date"],
    "category": ["category", "product_category", "segment", "department", "plan", "tier"],
    "region": ["region", "country", "state", "territory", "market", "area", "city"],
    "product": ["product", "product_name", "sku", "item", "item_name"],
    "customer": ["customer", "customer_id", "customer_name", "client", "account", "company"],
    "order_id": ["order_id", "transaction_id", "invoice_id", "receipt_id"],
}

AMBIGUOUS_TRIGGERS: Dict[str, Dict[str, object]] = {
    "top": {
        "prompt": "How would you like to rank 'top' items?",
        "options": ["By Total Revenue", "By Total Profit", "By Transaction Count / Quantity"],
    },
    "best": {
        "prompt": "Which metric defines 'best' performance?",
        "options": ["Highest Total Revenue", "Highest Total Profit", "Highest Profit Margin (%)"],
    },
    "underperforming": {
        "prompt": "Which metric should identify underperforming segments?",
        "options": ["Lowest Total Revenue", "Lowest Total Profit", "Lowest Profit Margin (%)"],
    },
    "performance": {
        "prompt": "Which performance metric would you like to analyze?",
        "options": ["Total Revenue", "Total Profit", "Profit Margin (%)", "Average Order Value"],
    },
}


@dataclass
class CustomMetric:
    """User-defined business metric formula."""

    name: str
    expression: str
    description: str


@dataclass
class SemanticModel:
    """Dataset-specific mapping of canonical business roles and custom metrics."""

    role_map: Dict[str, Optional[str]]
    date_candidates: List[str] = field(default_factory=list)
    custom_metrics: Dict[str, CustomMetric] = field(default_factory=dict)

    def add_custom_metric(self, name: str, expression: str, description: str = "") -> None:
        key = name.strip().lower().replace(" ", "_")
        self.custom_metrics[key] = CustomMetric(name=key, expression=expression.strip(), description=description.strip())

    def to_prompt_dict(self) -> Dict[str, object]:
        return {
            "mapped_roles": {k: v for k, v in self.role_map.items() if v is not None},
            "canonical_metrics": {
                "revenue": f"SUM({self.role_map['revenue']})" if self.role_map.get("revenue") else None,
                "profit": f"SUM({self.role_map['profit']})" if self.role_map.get("profit") else None,
                "profit_margin_pct": (
                    f"SUM({self.role_map['profit']}) / NULLIF(SUM({self.role_map['revenue']}), 0) * 100"
                    if self.role_map.get("profit") and self.role_map.get("revenue")
                    else None
                ),
                "average_order_value": (
                    f"SUM({self.role_map['revenue']}) / NULLIF(COUNT(DISTINCT {self.role_map['order_id']}), 0)"
                    if self.role_map.get("revenue") and self.role_map.get("order_id")
                    else (f"AVG({self.role_map['revenue']})" if self.role_map.get("revenue") else None)
                ),
            },
            "custom_metrics": {
                k: {"expression": m.expression, "description": m.description}
                for k, m in self.custom_metrics.items()
            },
        }


def infer_semantic_model(df: pd.DataFrame) -> SemanticModel:
    """Automatically map dataset columns to canonical business roles without guessing unsafe types."""
    cols = list(df.columns)
    norm_to_orig = {c.strip().lower().replace(" ", "_"): c for c in cols}
    role_map: Dict[str, Optional[str]] = {role: None for role in ROLE_PATTERNS}
    date_candidates: List[str] = []

    for col in cols:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or "date" in col.lower():
            date_candidates.append(col)

    for role, aliases in ROLE_PATTERNS.items():
        # 1. Exact alias match
        for alias in aliases:
            if alias in norm_to_orig:
                candidate = norm_to_orig[alias]
                if role in {"revenue", "profit", "cost", "discount", "quantity"}:
                    if not pd.api.types.is_numeric_dtype(df[candidate]):
                        continue
                role_map[role] = candidate
                break
        if role_map[role] is not None:
            continue
        # 2. Substring match
        for norm_col, orig_col in norm_to_orig.items():
            if any(alias in norm_col for alias in aliases):
                if role in {"revenue", "profit", "cost", "discount", "quantity"}:
                    if not pd.api.types.is_numeric_dtype(df[orig_col]):
                        continue
                role_map[role] = orig_col
                break

    if role_map["date"] is None and date_candidates:
        role_map["date"] = date_candidates[0]

    return SemanticModel(role_map=role_map, date_candidates=date_candidates)


def detect_ambiguity(question: str, semantic_model: SemanticModel) -> Optional[Dict[str, object]]:
    """Detect underspecified business questions that require clarification before querying."""
    q = question.strip().lower()
    explicit_metrics = (
        "revenue", "sales", "profit", "margin", "aov", "average order",
        "average transaction", "quantity", "units", "count", "discount", "cost", "mrr",
    )
    has_explicit_metric = any(m in q for m in explicit_metrics) or any(
        cm in q for cm in semantic_model.custom_metrics
    )

    # Check ambiguous date column when user mentions time but multiple date columns exist
    if len(semantic_model.date_candidates) > 1 and any(w in q for w in ("month", "quarter", "year", "q1", "q2", "q3", "q4")):
        mentioned = [d for d in semantic_model.date_candidates if d.lower() in q]
        if not mentioned:
            return {
                "ambiguous_term": "date column",
                "clarification_question": "Your dataset has multiple date columns. Which date should be used?",
                "options": semantic_model.date_candidates,
            }

    if not has_explicit_metric:
        for trigger, payload in AMBIGUOUS_TRIGGERS.items():
            if trigger in q:
                return {
                    "ambiguous_term": trigger,
                    "clarification_question": payload["prompt"],
                    "options": payload["options"],
                }

    return None
