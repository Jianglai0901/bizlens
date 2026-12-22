"""Regression tests from 137-dataset domestic/international real-data round."""

import numpy as np
import pandas as pd

from bizlens.core.schema import SmartSchemaMapper
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def _attr(df, name="t"):
    r = run_one_click_analysis(df, dataset_name=name)
    return r, r.sections.get("attribution")


def test_price_metric_averaged_not_summed():
    dates = pd.date_range("2026-10-01", "2026-12-21", freq="B")
    df = pd.DataFrame({"Date": dates, "Close": 100.0, "Open": 99.0, "Volume": 1000})
    r, at = _attr(df)
    assert r.schema.metric == "Close"
    assert at is not None
    pct = float(at.summary_kpis["当期环比变动"].strip("%"))
    assert abs(pct) < 1.0  # flat price must not "crash" from partial month
    assert at.summary_kpis["聚合口径"].startswith("均值")


def test_panel_common_entity_mean_no_fake_growth():
    rows = []
    for y in range(2000, 2025):
        n = 5 if y < 2024 else 50  # coverage explosion in last year
        for i in range(n):
            rows.append({"Entity": f"C{i}", "Code": f"C{i}", "Year": y,
                         "Diabetes prevalence (% of population)": 10.0})
    r, at = _attr(pd.DataFrame(rows))
    assert "Entity" in r.schema.dimensions
    pct = float(at.summary_kpis["当期环比变动"].strip("%"))
    assert abs(pct) < 1.0
    assert "共同覆盖" in at.insights[0].finding


def test_anomaly_native_yearly_frequency():
    rows = [{"Entity": "World", "Year": y, "Share of land covered by forest": 30.0 + (y % 3)}
            for y in range(1990, 2025)]
    r, at = _attr(pd.DataFrame(rows))
    text = " ".join(i.title + i.finding for i in at.insights)
    assert "周度异常" not in text  # no fake weekly resampling of yearly data


def test_demo_anomaly_and_gmv_unchanged():
    r, at = _attr(generate_demo_orders(), "demo")
    assert at.summary_kpis["当期环比变动"] == "-3.30%"
    text = " ".join(i.title + i.finding for i in at.insights)
    table_text = " ".join(str(v) for t in at.tables.values() for v in t.astype(str).values.ravel())
    assert "直播间" in text + table_text  # collapsing channel still detected


def test_epoch_ms_not_metric():
    n = 100
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="D"),
        "open_time_ms": 1_700_000_000_000 + np.arange(n) * 86_400_000,
        "open": 100.0, "close": 101.0, "volume": 5.0,
    })
    assert SmartSchemaMapper.infer(df).metric == "close"


def test_month_column_not_metric():
    df = pd.DataFrame({
        "year": [2020] * 12 + [2021] * 12,
        "month": list(range(1, 13)) * 2,
        "ch4_ppb_average": np.linspace(1800, 1900, 24),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.metric == "ch4_ppb_average"


def test_account_balance_is_metric_not_user():
    df = pd.DataFrame({
        "country": ["A", "B"] * 15, "year": list(range(2000, 2030)),
        "Current account balance (% of GDP)": np.linspace(-2, 3, 30),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.user_id is None
    assert s.metric == "Current account balance (% of GDP)"


def test_long_metric_names_with_years():
    df = pd.DataFrame({
        "Entity": ["A", "B"] * 15, "Year": list(range(1990, 2020)),
        "Average years of schooling": np.linspace(2, 12, 30),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.metric == "Average years of schooling"
    assert s.timestamp == "Year"


def test_yyyy_dot_m_date_and_metric():
    df = pd.DataFrame({
        "统计时间": [2024.1, 2024.2, 2024.3, 2024.11, 2024.12, 2025.1] * 4,
        "全社会用电量": np.linspace(100, 200, 24),
        "全社会用电量同比": np.linspace(1, 5, 24),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.timestamp == "统计时间"
    assert s.metric == "全社会用电量"


def test_fundflow_and_reserve_ratio_metric_choice():
    df = pd.DataFrame({
        "日期": pd.date_range("2026-01-01", periods=30, freq="D"),
        "上证-收盘价": np.linspace(4000, 4100, 30),
        "主力净流入-净额": np.linspace(-1e9, 1e9, 30),
    })
    assert SmartSchemaMapper.infer(df).metric == "主力净流入-净额"
    df2 = pd.DataFrame({
        "公布时间": pd.date_range("2020-01-01", periods=30, freq="30D"),
        "大型金融机构-调整后": np.linspace(12, 9, 30),
        "消息公布次日指数涨跌-上证": np.linspace(-1, 1, 30),
    })
    assert SmartSchemaMapper.infer(df2).metric == "大型金融机构-调整后"


def test_rank_index_not_metric_and_close_beats_open():
    df = pd.DataFrame({"word": [f"词{i}" for i in range(30)], "index": np.arange(1, 31, dtype=float)})
    assert SmartSchemaMapper.infer(df).metric != "index"
    df2 = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=30, freq="D"),
        "open": np.linspace(10, 11, 30), "close": np.linspace(10.5, 11.5, 30),
    })
    assert SmartSchemaMapper.infer(df2).metric == "close"


def test_publish_time_caution():
    df = pd.DataFrame({
        "publish_time": pd.date_range("2020-01-01", periods=60, freq="30D"),
        "popularity": np.linspace(50, 100, 60),
        "artist": ["a", "b"] * 30,
    })
    r, at = _attr(df)
    text = " ".join(i.title for i in at.insights)
    assert "发布时间" in text
