"""Unit tests for deterministic business analytics engines & statistical rigor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bizlens.engine import run_one_click_analysis
from conftest import make_abtest_fixture, make_funnel_events_fixture, make_orders_fixture


def test_ecommerce_end_to_end_pipeline() -> None:
    df = make_orders_fixture()
    report = run_one_click_analysis(df, dataset_name="orders_test")

    assert "quality" in report.sections
    assert "attribution" in report.sections
    assert "ecommerce" in report.sections
    assert "cohort" in report.sections
    assert "drivers" in report.sections

    assert "rfm_high_value_churn_risk_users" in report.actionable_exports
    churn_df = report.actionable_exports["rfm_high_value_churn_risk_users"]
    assert len(churn_df) >= 20
    assert set(churn_df["RFM分层"].unique()).issubset({"重要保持客户", "重要挽留客户"})

    assert "pareto_abc_classification" in report.actionable_exports
    pareto_df = report.actionable_exports["pareto_abc_classification"]
    assert abs(float(pareto_df["营收占比(%)"].sum()) - 100.0) < 0.2


def test_growth_funnel_bottleneck_detection() -> None:
    df = make_funnel_events_fixture()
    report = run_one_click_analysis(df, dataset_name="events_test")

    assert "funnel" in report.sections
    assert "cohort" in report.sections
    funnel_sec = report.sections["funnel"]
    assert funnel_sec.summary_kpis["最大流失瓶颈"] == "加入购物车→提交订单"


def test_ab_experiment_significance_and_srm_guardrail() -> None:
    df = make_abtest_fixture()
    report = run_one_click_analysis(df, dataset_name="ab_test")
    assert "ab_test" in report.sections
    ab_sec = report.sections["ab_test"]
    assert "通过" in str(ab_sec.summary_kpis["分流比例校验(SRM)"])
    assert "✅" in str(ab_sec.summary_kpis["最终决策建议"])

    rng = np.random.default_rng(123)
    bad_df = pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(2000)],
            "ab_group": ["control"] * 1500 + ["treatment"] * 500,
            "converted": rng.integers(0, 2, size=2000),
            "revenue": rng.uniform(0, 100, size=2000),
        }
    )
    bad_report = run_one_click_analysis(bad_df, dataset_name="srm_broken_exp")
    bad_ab = bad_report.sections["ab_test"]
    assert "异常" in str(bad_ab.summary_kpis["分流比例校验(SRM)"])
    assert "SRM" in str(bad_ab.summary_kpis["最终决策建议"])
    assert bad_ab.insights[0].severity == "critical"
