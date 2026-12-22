"""Regression tests from 37 Chinese-enterprise real datasets (2026-12-22)."""

import numpy as np
import pandas as pd

from bizlens.core.dates import parse_datetime_series
from bizlens.core.schema import SmartSchemaMapper
from bizlens.engine import run_one_click_analysis


def test_baidu_hotsearch_index_is_metric():
    # Real Baidu heat index values are large and irregular; a 1..N
    # sequence is a rank, not heat (round-2 evening snapshot).
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"word": [f"词{i}" for i in range(30)], "index": rng.integers(10_000, 9_000_000, 30).astype(float)})
    assert SmartSchemaMapper.infer(df).metric == "index"


def test_douban_rate_beats_cover_size():
    df = pd.DataFrame({
        "title": [f"片{i}" for i in range(30)],
        "rate": np.linspace(6, 9.5, 30),
        "cover_x": [1080] * 30,
        "cover_y": [1920] * 30,
    })
    assert SmartSchemaMapper.infer(df).metric == "rate"


def test_fund_rank_serial_not_metric():
    df = pd.DataFrame({
        "序号": range(1, 31),
        "基金简称": [f"基金{i}" for i in range(30)],
        "日期": ["2026-12-21"] * 30,
        "单位净值": np.linspace(0.5, 7.0, 30),
        "日增长率": np.linspace(-2, 2, 30),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.metric == "单位净值"
    assert s.timestamp == "日期"


def test_netease_popularity_beats_rank_even_when_constant():
    df = pd.DataFrame({
        "rank": range(1, 31),
        "name": [f"歌{i}" for i in range(30)],
        "duration_ms": np.arange(150000, 180000, 1000),
        "popularity": [100.0] * 30,
        "score": [100] * 30,
    })
    assert SmartSchemaMapper.infer(df).metric in ("popularity", "score")


def test_nbs_yyyymm_date_and_item_dimension():
    df = pd.DataFrame({
        "date": [202601, 202602, 202603] * 10,
        "item": ["全国城镇调查失业率", "青年失业率", "25-59岁失业率"] * 10,
        "value": np.linspace(4.0, 6.0, 30),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.timestamp == "date"
    assert s.item_id is None
    assert "item" in s.dimensions
    parsed = parse_datetime_series(df["date"])
    assert parsed.dt.year.iloc[0] == 2026 and parsed.dt.month.iloc[0] == 1


def test_sse_yyyymmdd_integer_date():
    df = pd.DataFrame({
        "信用交易日期": [20261218, 20261221, 20261222] * 10,
        "融资余额": np.linspace(1.1e12, 1.2e12, 30),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.timestamp == "信用交易日期"
    parsed = parse_datetime_series(df["信用交易日期"])
    assert str(parsed.iloc[1].date()) == "2026-12-21"


def test_compact_date_string_and_invalid_month_rejected():
    parsed = parse_datetime_series(pd.Series(["202611", "202612"]))
    assert parsed.dt.month.tolist() == [11, 12]
    df = pd.DataFrame({"date": [202613, 202614] * 10, "value": range(20)})
    assert SmartSchemaMapper.infer(df).timestamp is None


def test_taobao_event_table_item_category_cohort():
    rng = np.random.default_rng(7)
    n = 3000
    df = pd.DataFrame({
        "user_id": rng.integers(1, 400, n),
        "item_id": rng.integers(1, 5000, n),
        "category_id": rng.integers(1, 200, n),
        "behavior_type": rng.choice(["pv", "cart", "buy"], n),
        "timestamp": 1511658000 + rng.integers(0, 7200, n),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.item_id == "item_id"
    assert "category_id" in s.dimensions
    r = run_one_click_analysis(df, dataset_name="taobao-like")
    assert "funnel" in r.sections
    assert "cohort" in r.sections
    assert "ecommerce" not in r.sections
