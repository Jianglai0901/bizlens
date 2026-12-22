"""Round-3 real-data fixes: compare-period walkback, level series, guards."""

import numpy as np
import pandas as pd

from bizlens.core.anomaly import detect_anomalies
from bizlens.core.schema import SmartSchemaMapper
from bizlens.engine import run_one_click_analysis


def test_annual_series_compares_recent_periods_not_first():
    df = pd.DataFrame(
        {"year": list(range(2000, 2026)), "value": np.linspace(50, 80, 26)}
    )
    r = run_one_click_analysis(df, dataset_name="annual")
    finding = r.sections["attribution"].insights[0].finding
    assert "2025" in finding and "2000" not in finding.split("与")[0]


def test_single_series_level_metric_averaged_not_summed():
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    df = pd.DataFrame(
        {"observation_date": dates.strftime("%Y-%m-%d"), "VIXCLS": 20.0 + np.arange(90) * 0.01}
    )
    r = run_one_click_analysis(df, dataset_name="vix")
    kpis = r.sections["attribution"].summary_kpis
    assert "均值" in str(kpis.get("聚合口径", ""))
    assert abs(float(str(kpis["当期均值"]).replace(",", "")) - 20.8) < 1.0


def test_trend_pct_no_inf_when_baseline_zero():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=6, freq="MS").strftime("%Y-%m-%d"),
            "pay_amount": [0.0, 100.0, 110.0, 120.0, 130.0, 140.0],
            "region": ["A"] * 6,
        }
    )
    r = run_one_click_analysis(df, dataset_name="zero-base")
    for tbl in r.sections["attribution"].tables.values():
        assert not np.isinf(tbl.select_dtypes("number").to_numpy()).any()


def test_anomaly_absurd_deviation_suppressed():
    s = pd.Series([0.001] * 10 + [5.0], index=[str(i) for i in range(11)])
    assert detect_anomalies(s) == []


def test_yr_column_is_year_axis_not_metric():
    df = pd.DataFrame(
        {"SEAS": ["DJF", "MAM"] * 20, "YR": list(range(1986, 2026)),
         "ANOM": np.linspace(-0.5, 1.0, 40)}
    )
    s = SmartSchemaMapper.infer(df)
    assert s.metric != "YR"


def test_user_count_column_not_user_id():
    df = pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=12, freq="MS").strftime("%Y-%m-%d"),
         "城市电话用户数": np.arange(12) * 100 + 5000,
         "业务收入": np.arange(12) * 10 + 1000}
    )
    s = SmartSchemaMapper.infer(df)
    assert s.user_id != "城市电话用户数"


def test_non_money_metric_no_ecommerce_gmv():
    df = pd.DataFrame(
        {
            "userId": [f"u{i}" for i in range(50)],
            "pubdate": pd.date_range("2026-01-01", periods=50, freq="D").strftime("%Y-%m-%d"),
            "评论数": np.arange(50) + 10,
        }
    )
    r = run_one_click_analysis(df, dataset_name="chart")
    assert "ecommerce" not in r.sections
