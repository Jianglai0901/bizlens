"""Top-level One-Click Auto-Routing Analysis Engine."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Optional
import pandas as pd

from bizlens import __version__

from bizlens.analyzers.attribution import run_attribution_analysis
from bizlens.analyzers.drivers import run_driver_analysis
from bizlens.analyzers.ecommerce import run_ecommerce_analysis
from bizlens.analyzers.growth import (
    run_ab_test_analysis,
    run_cohort_analysis,
    run_funnel_analysis,
)
from bizlens.analyzers.quality import run_quality_analysis
from bizlens.core.models import AnalysisReport, AnalysisSection, InsightCard, SchemaMapping
from bizlens.core.schema import SmartSchemaMapper


def run_one_click_analysis(
    df: pd.DataFrame,
    dataset_name: str = "business_dataset",
    schema: Optional[SchemaMapping] = None,
    lang: str = "zh",
) -> AnalysisReport:
    """Execute end-to-end automated business analysis in the requested language ('zh' or 'en')."""
    active_schema = schema or SmartSchemaMapper.infer(df)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Event-level tables (one row per behaviour event, no order id) are not
    # order tables: running RFM on them treats page views as purchases.
    # Cohort retention stays enabled: first-seen activity cohorts are valid.
    is_event_level = bool(active_schema.event_col and not active_schema.order_id)

    runners = [
        run_quality_analysis,
        run_attribution_analysis,
        *([] if is_event_level else [run_ecommerce_analysis]),
        run_cohort_analysis,
        run_funnel_analysis,
        run_ab_test_analysis,
        run_driver_analysis,
    ]

    sections: dict[str, AnalysisSection] = {}
    all_insights: list[InsightCard] = []
    all_exports: dict[str, pd.DataFrame] = {}

    for runner in runners:
        section = runner(df, active_schema, lang=lang)
        if section is not None:
            sections[section.key] = section
            all_insights.extend(section.insights)
            all_exports.update(section.actionable_exports)

    # Run manifest: enough provenance to reproduce or audit this report —
    # which data (content hash), which field mapping, which modules ran.
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()[:16]
    manifest = {
        "bizlens_version": __version__,
        "generated_at": generated_at,
        "dataset_name": dataset_name,
        "row_count": len(df),
        "col_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "data_hash_sha256_prefix": data_hash,
        "schema_mapping": active_schema.to_dict(),
        "modules_run": list(sections.keys()),
        "lang": lang,
    }

    return AnalysisReport(
        run_manifest=manifest,
        dataset_name=dataset_name,
        generated_at=generated_at,
        row_count=len(df),
        col_count=df.shape[1],
        schema=active_schema,
        sections=sections,
        all_insights=all_insights,
        actionable_exports=all_exports,
        lang=lang,
    )
