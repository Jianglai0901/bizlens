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

    def detected_capabilities(self) -> dict[str, bool]:
        """Return which analytical engines can run given this schema."""
        has_time_metric = bool(self.timestamp and self.metric)
        has_rfm = bool(self.user_id and self.timestamp and self.metric)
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
    llm_narrative: Optional[str] = None
    active_skill_name: Optional[str] = None
    lang: str = "zh"
