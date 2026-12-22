"""Regression tests for statistical wording and module routing.

These guard three interview-critical failure modes:
1. Non-significant segment differences must not be described as significant.
2. Event-level funnel tables must not trigger RFM / cohort analysis.
3. The conversion column must not be reported as a driver of revenue.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bizlens.engine import run_one_click_analysis
from conftest import make_abtest_fixture, make_funnel_events_fixture


def test_nonsignificant_segment_difference_is_worded_honestly() -> None:
    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(n)],
            "order_date": pd.date_range("2026-01-01", periods=n, freq="h").strftime("%Y-%m-%d"),
            "region": rng.choice(["华东", "华南", "华北"], size=n),
            # Amount is independent of region by construction.
            "pay_amount": rng.normal(400, 80, size=n).round(2),
        }
    )
    report = run_one_click_analysis(df, dataset_name="nonsig_test")
    drivers = report.sections["drivers"]
    finding = drivers.insights[0].finding
    action = drivers.insights[0].action
    assert "未发现显著组间差异" in finding
    assert "分化最显著" not in finding
    assert "高显著性维度" not in action
    assert "不建议据此做分层" in action


def test_event_level_table_skips_rfm_but_keeps_cohort() -> None:
    df = make_funnel_events_fixture()
    report = run_one_click_analysis(df, dataset_name="funnel_test")
    assert "funnel" in report.sections
    # RFM would treat page views as purchases; activity cohort is valid.
    assert "ecommerce" not in report.sections
    assert "cohort" in report.sections


def test_conversion_column_is_not_a_revenue_driver() -> None:
    df = make_abtest_fixture()
    report = run_one_click_analysis(df, dataset_name="ab_test")
    drivers = report.sections["drivers"]
    assert "converted" not in drivers.insights[0].finding
    for table in drivers.tables.values():
        if "特征字段" in table.columns:
            assert "converted" not in set(table["特征字段"])
