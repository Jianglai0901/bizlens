"""Unified data models for BizLens analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import pandas as pd


@dataclass
class SchemaMapping:
    """Semantic role mapping for dataset columns."""

    user_id: Optional[str] = None
    timestamp: Optional[str] = None
    metric: Optional[str] = None
    quantity: Optional[str] = None
    order_id: Optional[str] = None
    item_id: Optional[str] = None
    dimensions: list[str] = field(default_factory=list)
    event_col: Optional[str] = None
    funnel_stages: list[str] = field(default_factory=list)
    group_col: Optional[str] = None
    conversion_col: Optional[str] = None
    confidence_notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the field-role mapping so it can be saved and reused.

        This is the minimal semantic layer: a mapping confirmed once for a
        recurring table should not have to be re-inferred (or re-corrected)
        on every run.
        """
        return {
            "user_id": self.user_id,
            "timestamp": self.timestamp,
            "metric": self.metric,
            "quantity": self.quantity,
            "order_id": self.order_id,
            "item_id": self.item_id,
            "dimensions": list(self.dimensions),
            "event_col": self.event_col,
            "funnel_stages": list(self.funnel_stages),
            "group_col": self.group_col,
            "conversion_col": self.conversion_col,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SchemaMapping":
        if not isinstance(data, dict):
            raise ValueError("字段映射必须是 JSON 对象")
        scalar_fields = {
            "user_id", "timestamp", "metric", "quantity", "order_id",
            "item_id", "event_col", "group_col", "conversion_col",
        }
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k in scalar_fields:
                kwargs[k] = v if isinstance(v, str) and v else None
            elif k in ("dimensions", "funnel_stages"):
                if isinstance(v, str):
                    kwargs[k] = [v] if v else []
                elif isinstance(v, (list, tuple)):
                    kwargs[k] = [str(x) for x in v if isinstance(x, str) and x]
                else:
                    kwargs[k] = []
        return cls(**kwargs)

    def validated_against(self, columns: Any) -> "SchemaMapping":
        """Drop role assignments pointing at columns that do not exist.

        A saved mapping reused on a renamed/changed table must degrade
        gracefully instead of crashing analyzers with KeyError.
        """
        cols = {str(c) for c in columns}
        scalar_fields = (
            "user_id", "timestamp", "metric", "quantity", "order_id",
            "item_id", "event_col", "group_col", "conversion_col",
        )
        kwargs: dict[str, Any] = {}
        for f in scalar_fields:
            v = getattr(self, f)
            kwargs[f] = v if v in cols else None
        kwargs["dimensions"] = [d for d in self.dimensions if d in cols]
        kwargs["funnel_stages"] = list(self.funnel_stages)
        kwargs["confidence_notes"] = dict(self.confidence_notes)
        return SchemaMapping(**kwargs)

    def detected_capabilities(self) -> dict[str, bool]:
        """Return which analytical engines can run given this schema."""
        has_time_metric = bool(self.timestamp and self.metric)
        is_event_level = bool(self.event_col and not self.order_id)
        has_rfm = bool(self.user_id and self.timestamp and self.metric) and not is_event_level
        has_pareto = bool(self.item_id and self.metric)
        has_cohort = bool(self.user_id and self.timestamp)
        has_funnel = bool(self.user_id and self.event_col)
        has_abtest = bool(self.group_col and (self.conversion_col or self.metric))
        return {
            "quality": True,
            "attribution": has_time_metric,
            "gmv_decomposition": has_rfm,
            "rfm": has_rfm,
            "pareto": has_pareto,
            "cohort": has_cohort,
            "funnel": has_funnel,
            "ab_test": has_abtest,
        }


@dataclass
class InsightCard:
    """Structured business insight card produced by deterministic rules."""

    module: str
    title: str
    finding: str
    root_cause: str
    action: str
    severity: str = "info"  # info | success | warning | critical


@dataclass
class AnalysisSection:
    """Output container for a single analytical module."""

    key: str
    title: str
    description: str = ""
    summary_kpis: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    insights: list[InsightCard] = field(default_factory=list)
    actionable_exports: dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """Top-level report aggregating all enabled analytical sections."""

    dataset_name: str
    generated_at: str
    row_count: int
    col_count: int
    schema: SchemaMapping
    sections: dict[str, AnalysisSection] = field(default_factory=dict)
    all_insights: list[InsightCard] = field(default_factory=list)
    actionable_exports: dict[str, pd.DataFrame] = field(default_factory=dict)
    run_manifest: dict[str, Any] = field(default_factory=dict)
    llm_narrative: Optional[str] = None
    active_skill_name: Optional[str] = None
    lang: str = "zh"
