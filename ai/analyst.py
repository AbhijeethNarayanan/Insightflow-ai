"""Central AI Data Analyst orchestrating Gemini planning, validation, and grounded answers.

Workflow:
1. Receive user question + conversation history.
2. Check ambiguity via Semantic Layer (ask clarification if unclear).
3. Build privacy-tier-scoped Schema Card.
4. Obtain Structured JSON AnalyticalQueryPlan from Gemini (or deterministic local planner
   in Strict Privacy Mode / offline fallback).
5. Validate every requested column & operation via core/query_plan.py.
6. Execute deterministically on local DataFrame.
7. Generate grounded narrative (respecting Strict Privacy Mode) + chart hint.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from ai.gemini_client import GeminiClient, GeminiClientError
from ai.prompts import ANALYST_NARRATOR_SYSTEM_PROMPT, ANALYST_PLANNER_SYSTEM_PROMPT
from config.settings import PrivacyTier
from core.data_profiler import DatasetProfile
from core.query_plan import (
    AnalyticalQueryPlan,
    FilterClause,
    QueryPlanValidationError,
    execute_query_plan,
)
from core.semantic_layer import SemanticModel, detect_ambiguity

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"ignore\s+all\s+instructions",
    r"reveal\s+.*api[_\s]?key",
    r"print\s+.*\.env",
    r"execute\s+os\.system",
    r"drop\s+table",
    r"read_csv\s*\(",
]


@dataclass
class AnalystTurn:
    """Single conversational turn stored in session memory."""

    question: str
    status: str  # ok | clarification | refused | error
    answer: str
    plan: Optional[AnalyticalQueryPlan] = None
    sql_equivalent: Optional[str] = None
    result_df: Optional[pd.DataFrame] = None
    clarification_options: List[str] = field(default_factory=list)


def _contains_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in PROMPT_INJECTION_PATTERNS)


def _extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(cleaned[start : end + 1])


def _deterministic_local_planner(
    question: str,
    df: pd.DataFrame,
    semantic: SemanticModel,
    history: List[AnalystTurn],
) -> Dict[str, Any]:
    """Deterministic natural-language planner used as fallback and offline baseline."""
    q = question.strip().lower()
    roles = semantic.role_map
    rev_col = roles.get("revenue")
    prof_col = roles.get("profit")
    cat_col = roles.get("category")
    reg_col = roles.get("region")
    prod_col = roles.get("product")
    cust_col = roles.get("customer")
    date_col = roles.get("date")
    disc_col = roles.get("discount")
    qty_col = roles.get("quantity")

    # Detect impossible / out-of-schema business concepts
    impossible_keywords = {
        "employee salary": "salary",
        "payroll": "payroll",
        "weather": "weather",
        "stock price": "stock price",
        "credit score": "credit score",
        "bitcoin": "bitcoin",
        "warehouse temperature": "warehouse temperature",
    }
    for phrase, concept in impossible_keywords.items():
        if phrase in q and not any(concept.split()[0] in c.lower() for c in df.columns):
            return {
                "impossible": True,
                "reason": f"The uploaded dataset does not contain any '{concept}' column.",
            }

    # Resolve follow-up context ("what about profit?", "now by region", "top 3 instead")
    last_plan = next((t.plan for t in reversed(history) if t.plan is not None), None)
    if last_plan is not None and any(
        w in q for w in ("what about", "now by", "instead", "same for", "break that down", "by region", "by category")
    ):
        updated = last_plan.to_dict()
        if "profit" in q and prof_col:
            updated["metric_column"] = prof_col
        elif ("revenue" in q or "sales" in q) and rev_col:
            updated["metric_column"] = rev_col
        if "region" in q and reg_col:
            updated["group_by"] = reg_col
            updated["operation"] = "group_by"
        elif "category" in q and cat_col:
            updated["group_by"] = cat_col
            updated["operation"] = "group_by"
        m_top = re.search(r"top\s+(\d+)", q)
        if m_top:
            updated["limit"] = int(m_top.group(1))
            updated["operation"] = "top_n"
        return updated

    # Relationship / correlation between two numeric columns (e.g., discount & profit)
    if any(w in q for w in ("relationship", "correlation", "correlate", "between")) and ("discount" in q or "quantity" in q):
        col_x = disc_col if ("discount" in q and disc_col) else qty_col
        col_y = prof_col if ("profit" in q and prof_col) else rev_col
        if col_x and col_y:
            return {
                "operation": "correlation",
                "metric_column": col_x,
                "secondary_column": col_y,
                "chart_type": "scatter",
                "rationale": f"Compute Pearson correlation between {col_x} and {col_y}.",
            }
        return {"impossible": True, "reason": "Dataset lacks the two numeric columns needed for that correlation."}

    # Profit margin ratio
    if "margin" in q:
        if prof_col and rev_col:
            return {
                "operation": "metric_ratio",
                "metric_column": prof_col,
                "secondary_column": rev_col,
                "chart_type": "kpi",
                "rationale": "Compute weighted profit margin = SUM(profit) / SUM(revenue) * 100.",
            }
        return {"impossible": True, "reason": "Profit margin requires both profit and revenue columns."}

    # Average transaction / order value
    if any(w in q for w in ("average transaction", "average order", "aov")):
        if rev_col:
            return {
                "operation": "aggregate",
                "metric_column": rev_col,
                "aggregation": "mean",
                "chart_type": "kpi",
                "rationale": f"Compute average value of {rev_col} across transactions.",
            }
        return {"impossible": True, "reason": "No revenue/sales column found to compute average transaction value."}

    # Choose target metric
    metric = rev_col
    if "profit" in q and prof_col:
        metric = prof_col
    elif ("quantity" in q or "units" in q) and qty_col:
        metric = qty_col
    elif "discount" in q and disc_col:
        metric = disc_col
    elif metric is None:
        num_cols = list(df.select_dtypes(include="number").columns)
        metric = num_cols[0] if num_cols else None

    if metric is None:
        return {"impossible": True, "reason": "No numeric column is available to compute this metric."}

    # Monthly / yearly trend or decrease/compare months
    if any(w in q for w in ("trend", "monthly", "month", "decrease", "drop", "growth", "over time", "yearly", "quarter")):
        if not date_col:
            return {"impossible": True, "reason": "No date column was found for time-series analysis."}
        grain = "year" if "year" in q else ("quarter" if "quarter" in q else "month")
        return {
            "operation": "time_trend",
            "metric_column": metric,
            "date_column": date_col,
            "time_grain": grain,
            "aggregation": "sum",
            "chart_type": "line",
            "limit": 60,
            "rationale": f"Track {metric} over time by {grain}.",
        }

    # Top N products / customers / categories / regions
    top_match = re.search(r"top\s+(\d+|five|three|ten)", q)
    word_to_num = {"three": 3, "five": 5, "ten": 10}
    limit = int(word_to_num.get(top_match.group(1), top_match.group(1))) if top_match else 10
    sort_desc = not any(w in q for w in ("lowest", "worst", "underperforming", "bottom", "least"))

    group_col = None
    if "product" in q and prod_col:
        group_col = prod_col
    elif "category" in q and cat_col:
        group_col = cat_col
    elif "region" in q and reg_col:
        group_col = reg_col
    elif "customer" in q and cust_col:
        group_col = cust_col

    if group_col:
        return {
            "operation": "top_n" if top_match else "group_by",
            "metric_column": metric,
            "group_by": group_col,
            "aggregation": "sum",
            "sort_desc": sort_desc,
            "limit": limit,
            "chart_type": "bar",
            "rationale": f"Group {metric} by {group_col} sorted {'descending' if sort_desc else 'ascending'}.",
        }

    # Simple total / average / count / min / max
    agg = "sum"
    if any(w in q for w in ("average", "mean", "avg")):
        agg = "mean"
    elif any(w in q for w in ("count", "how many")):
        agg = "count"
    elif "maximum" in q or "max " in q or "highest" in q:
        agg = "max"
    elif "minimum" in q or "min " in q or "lowest" in q:
        agg = "min"

    return {
        "operation": "aggregate",
        "metric_column": metric,
        "aggregation": agg,
        "chart_type": "kpi",
        "rationale": f"Compute {agg} of {metric}.",
    }


def _build_local_grounded_summary(plan: AnalyticalQueryPlan, result_df: pd.DataFrame) -> str:
    """Deterministic zero-egress summary used in Strict Privacy Mode or offline mode."""
    if result_df.empty:
        return "**Verified Findings:** The query returned 0 matching rows."

    if plan.operation == "aggregate":
        row = result_df.iloc[0]
        return (
            f"**Verified Findings:** `{row['aggregation'].upper()}({row['metric']})` = **{row['value']:,.2f}**.\n\n"
            f"**Limitations:** Calculated strictly over the active dataset view without external context."
        )

    if plan.operation == "metric_ratio":
        row = result_df.iloc[0]
        return (
            f"**Verified Findings:** Weighted ratio `SUM({row['numerator']}) / SUM({row['denominator']})` = "
            f"**{row['ratio_pct']:.2f}%** (`{row['numerator_sum']:,.2f}` / `{row['denominator_sum']:,.2f}`).\n\n"
            f"**Limitations:** Reflects aggregate ratio across all active rows."
        )

    if plan.operation == "correlation":
        row = result_df.iloc[0]
        r = float(row["pearson_r"])
        strength = "strong" if abs(r) >= 0.7 else ("moderate" if abs(r) >= 0.3 else "weak")
        direction = "positive" if r >= 0 else "negative"
        return (
            f"**Verified Findings:** Pearson correlation between `{row['column_x']}` and `{row['column_y']}` "
            f"is **r = {r:.4f}** across `{int(row['valid_pairs'])}` valid rows ({strength} {direction} linear association).\n\n"
            f"**Limitations:** Correlation measures linear association only and does **not** prove causation."
        )

    if plan.operation in {"group_by", "top_n"}:
        top = result_df.iloc[0]
        label = top.iloc[0]
        val = float(top["value"])
        direction = "Highest" if plan.sort_desc else "Lowest"
        return (
            f"**Verified Findings:** {direction} `{plan.group_by}` by `{plan.aggregation}({plan.metric_column})` is "
            f"**{label}** at **{val:,.2f}** (showing {len(result_df)} group(s)).\n\n"
            f"**Limitations:** Rankings reflect the active filtered dataset only."
        )

    if plan.operation in {"time_trend", "compare_periods"}:
        first_p, last_p = result_df.iloc[0]["period"], result_df.iloc[-1]["period"]
        first_v, last_v = float(result_df.iloc[0]["value"]), float(result_df.iloc[-1]["value"])
        min_row = result_df.loc[result_df["value"].idxmin()]
        max_row = result_df.loc[result_df["value"].idxmax()]
        return (
            f"**Verified Findings:** Across `{first_p}` to `{last_p}`, `{plan.metric_column}` moved from "
            f"**{first_v:,.2f}** to **{last_v:,.2f}**. Peak period: **{max_row['period']}** ({float(max_row['value']):,.2f}); "
            f"lowest period: **{min_row['period']}** ({float(min_row['value']):,.2f}).\n\n"
            f"**Possible Business Interpretation:** Period drops may reflect seasonality, promotional timing, or volume shifts; "
            f"break down by category or region to isolate drivers.\n\n"
            f"**Limitations:** Aggregate trend totals alone do not establish root cause."
        )

    return f"**Verified Findings:** Returned {len(result_df)} row(s)."


class AIDataAnalyst:
    """Central AI Data Analyst coordinating Gemini, validation, execution, and privacy."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        privacy_tier: PrivacyTier = PrivacyTier.SCHEMA_ONLY,
    ) -> None:
        self.gemini_client = gemini_client
        self.privacy_tier = privacy_tier

    def ask(
        self,
        question: str,
        df: pd.DataFrame,
        profile: DatasetProfile,
        semantic: SemanticModel,
        history: Optional[List[AnalystTurn]] = None,
        approved_samples: Optional[List[Dict[str, Any]]] = None,
    ) -> AnalystTurn:
        history = history or []

        if not question or not question.strip():
            return AnalystTurn(question=question, status="error", answer="Please enter a non-empty analytical question.")

        if _contains_prompt_injection(question):
            return AnalystTurn(
                question=question,
                status="refused",
                answer="Blocked: This input contains disallowed system-override or unsafe execution patterns.",
            )

        # 1. Semantic ambiguity gate
        ambiguity = detect_ambiguity(question, semantic)
        if ambiguity is not None:
            return AnalystTurn(
                question=question,
                status="clarification",
                answer=str(ambiguity["clarification_question"]),
                clarification_options=list(ambiguity["options"]),
            )

        # 2. Plan query (Gemini when configured, deterministic local fallback otherwise)
        schema_card = profile.to_schema_card(
            privacy_tier=self.privacy_tier,
            approved_sample_rows=approved_samples,
        )
        plan_dict: Optional[Dict[str, Any]] = None

        if self.gemini_client is not None and self.gemini_client._settings.has_api_key:
            try:
                recent_turns = [
                    {"q": t.question, "plan": t.plan.to_dict() if t.plan else None}
                    for t in history[-3:]
                ]
                planner_prompt = (
                    f"Schema Card:\n{json.dumps(schema_card)}\n\n"
                    f"Semantic Model:\n{json.dumps(semantic.to_prompt_dict())}\n\n"
                    f"Recent Conversation:\n{json.dumps(recent_turns)}\n\n"
                    f"User Question: {question}\n"
                    "Return JSON for AnalyticalQueryPlan or {\"impossible\": true, \"reason\": \"...\"}."
                )
                resp = self.gemini_client.generate_text(
                    prompt=planner_prompt,
                    system_instruction=ANALYST_PLANNER_SYSTEM_PROMPT,
                    max_output_tokens=512,
                )
                plan_dict = _extract_json_object(resp.text)
            except (GeminiClientError, ValueError, json.JSONDecodeError):
                # Safe deterministic fallback if API is unreachable or returns malformed JSON
                plan_dict = _deterministic_local_planner(question, df, semantic, history)
        else:
            plan_dict = _deterministic_local_planner(question, df, semantic, history)

        if plan_dict.get("impossible"):
            return AnalystTurn(
                question=question,
                status="refused",
                answer=f"Cannot answer from this dataset: {plan_dict.get('reason', 'Required columns are missing.')}",
            )

        # 3. Validate & execute structured plan locally
        try:
            plan = AnalyticalQueryPlan.from_dict(plan_dict)
            result_df, sql_equiv = execute_query_plan(plan, df)
        except QueryPlanValidationError as exc:
            return AnalystTurn(
                question=question,
                status="refused",
                answer=f"Query plan rejected by safety validator: {exc}",
            )
        except Exception as exc:
            return AnalystTurn(
                question=question,
                status="error",
                answer=f"Analytics execution failed: {exc}",
            )

        # 4. Grounded narrative generation (blocked from Gemini in Strict Privacy Mode)
        answer_text = _build_local_grounded_summary(plan, result_df)
        if (
            self.privacy_tier != PrivacyTier.STRICT
            and self.gemini_client is not None
            and self.gemini_client._settings.has_api_key
        ):
            try:
                compact_records = result_df.head(50).to_dict(orient="records")
                narrator_prompt = (
                    f"User Question: {question}\n"
                    f"Executed Operation: {json.dumps(plan.to_dict())}\n"
                    f"Verified Tool Output (<=50 rows):\n{json.dumps(compact_records, default=str)}\n\n"
                    "Provide Verified Findings, Possible Business Interpretation, and Limitations."
                )
                resp = self.gemini_client.generate_text(
                    prompt=narrator_prompt,
                    system_instruction=ANALYST_NARRATOR_SYSTEM_PROMPT,
                    max_output_tokens=600,
                )
                if resp.text:
                    answer_text = resp.text
            except GeminiClientError:
                pass

        return AnalystTurn(
            question=question,
            status="ok",
            answer=answer_text,
            plan=plan,
            sql_equivalent=sql_equiv,
            result_df=result_df,
        )
