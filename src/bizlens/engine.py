"""Top-level One-Click Auto-Routing Analysis Engine."""

from __future__ import annotations

import hashlib
import re

import numpy as np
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

_MONEY_RE = re.compile(r"^[\s]*[-+]?[¥$€£]?[\s]*[-+]?[\d,]+(\.\d+)?\s*%?[\s]*$")
_ID_LIKE_RE = re.compile(r"(^|_)(id|code|no|number|phone|zip|postal)($|_)", re.IGNORECASE)
_METRIC_LIKE_RE = re.compile(
    r"amount|price|revenue|sales|gmv|charges?|fare|cost|pay|金额|价格|营收|收入|费用|实付|成交额",
    re.IGNORECASE,
)


def _sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Make arbitrary user frames safe for every analyzer.

    Real uploads arrive with duplicate headers, categorical dtypes,
    list/dict cells (JSON columns), inf values, currency strings
    (``¥1,299.00``), blank-string numerics (Telco ``TotalCharges``) and
    literal ``"nan"``/``"None"`` strings.  Normalising once here keeps
    each analyzer simple and prevents crashes / nan-inf leakage into
    report text.
    """
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    # Column names: strings, de-duplicated (x, x.1, ... like pandas read_csv).
    seen: dict[str, int] = {}
    cols: list[str] = []
    for c in out.columns:
        name = str(c)
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    out.columns = cols

    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
            out[col] = s
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if pd.api.types.is_float_dtype(s):
                out[col] = s.replace([np.inf, -np.inf], np.nan)
            continue
        # pandas 3 gives text columns a dedicated string dtype, not object.
        if s.dtype != object and not pd.api.types.is_string_dtype(s):
            continue
        # Unhashable cells (list/dict/set from JSON) break groupby/nunique.
        sample = s.dropna().head(50)
        if any(isinstance(v, (list, dict, set)) for v in sample):
            out[col] = s.map(lambda v: str(v) if isinstance(v, (list, dict, set)) else v)
            s = out[col]
        # Literal missing markers typed as strings.
        out[col] = s.replace({"nan": np.nan, "NaN": np.nan, "None": np.nan, "null": np.nan})
        s = out[col]
        # Currency / percent / blank-string numerics -> float.
        if _ID_LIKE_RE.search(col.replace(" ", "_")):
            continue
        non_null = s.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if len(non_null) < 3:
            continue
        parseable = non_null.str.match(_MONEY_RE)
        threshold = 0.5 if _METRIC_LIKE_RE.search(col) else 0.85
        if float(parseable.mean()) >= threshold:
            cleaned = (
                s.astype(str)
                .str.replace(r"[¥$€£,\s%]", "", regex=True)
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            )
            converted = pd.to_numeric(cleaned, errors="coerce")
            converted = converted.replace([np.inf, -np.inf], np.nan)
            if converted.notna().sum() >= max(3, len(non_null) * threshold):
                out[col] = converted
    return out


def run_one_click_analysis(
    df: pd.DataFrame,
    dataset_name: str = "business_dataset",
    schema: Optional[SchemaMapping] = None,
    lang: str = "zh",
) -> AnalysisReport:
    """Execute end-to-end automated business analysis in the requested language ('zh' or 'en')."""
    df = _sanitize_frame(df)
    active_schema = schema.validated_against(df.columns) if schema else SmartSchemaMapper.infer(df)

    # Unit-price tables (UCI Online Retail: Quantity x UnitPrice) have no
    # amount column; using the unit price as GMV understates revenue by the
    # quantity factor. Derive the line amount once, here.
    if (
        active_schema.metric
        and active_schema.quantity
        and active_schema.metric in df.columns
        and active_schema.quantity in df.columns
        and re.search(r"unit_?price|单价", active_schema.metric.replace(" ", "_"), re.IGNORECASE)
    ):
        derived = "成交金额(数量×单价)"
        df = df.copy()
        df[derived] = (
            pd.to_numeric(df[active_schema.quantity], errors="coerce")
            * pd.to_numeric(df[active_schema.metric], errors="coerce")
        )
        active_schema.confidence_notes["metric"] = (
            f"由 `{active_schema.quantity}` × `{active_schema.metric}` 派生行金额作为核心指标"
        )
        active_schema.metric = derived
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
