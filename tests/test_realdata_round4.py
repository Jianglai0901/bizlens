"""Round-4 real-data regressions: 117 newest datasets, Chinese enterprise
sources (Sina Finance, Bilibili, Weibo, NetEase Music, NBS via AKShare)
plus World Bank / OWID latest. Each test mirrors a failure those files
exposed."""
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

from bizlens.core.dates import parse_datetime_series, safe_span_days
from bizlens.core.schema import SmartSchemaMapper
from bizlens.engine import run_one_click_analysis


def test_centuries_span_does_not_crash():
    # OWID life-expectancy starts in 1543; (max-min) overflows Timedelta.
    df = pd.DataFrame({
        "Entity": ["China"] * 60 + ["France"] * 60,
        "Year": list(range(1543, 1603)) + list(range(1964, 2024)),
        "Life expectancy": [40.0 + i * 0.3 for i in range(120)],
    })
    report = run_one_click_analysis(df, dataset_name="life")
    assert report.sections  # no OutOfBoundsDatetime
    s = parse_datetime_series(pd.Series([1678] + list(range(1964, 2024))))
    assert safe_span_days(s) > 365 * 300  # 1678->2023, beyond Timedelta range


def test_chinese_statistical_periods_are_time_axis():
    # 国家统计局 CPI: 月份 = "2026年11月份"; GDP: 季度 = "2026年第1-3季度"
    df = pd.DataFrame({
        "月份": [f"2025年{m}月份" for m in range(1, 13)] + [f"2026年{m}月份" for m in range(1, 7)],
        "全国-当月": [100.0 + i * 0.1 for i in range(18)],
    })
    schema = SmartSchemaMapper.infer(df)
    assert schema.timestamp == "月份"
    parsed = parse_datetime_series(df["月份"])
    assert parsed.notna().all() and parsed.max().year == 2026

    gdp = pd.DataFrame({
        "季度": [f"202{y}年第{q}季度" for y in (4, 5, 6) for q in (1, 2, 3, 4)],
        "国内生产总值-绝对值": [300000.0 + i * 1000 for i in range(12)],
    })
    assert SmartSchemaMapper.infer(gdp).timestamp == "季度"
    assert parse_datetime_series(gdp["季度"]).notna().all()


def test_epoch_pubdate_is_timestamp_not_metric():
    # Bilibili ranking: pubdate/ctime are unix seconds; metric must be a
    # real engagement count, never the epoch value.
    base = 1_760_000_000
    df = pd.DataFrame({
        "title": [f"video{i}" for i in range(50)],
        "tname": ["科技"] * 25 + ["游戏"] * 25,
        "pubdate": [base + i * 3600 for i in range(50)],
        "ctime": [base + i * 3600 for i in range(50)],
        "stat.view": [10000 + i * 137 for i in range(50)],
    })
    schema = SmartSchemaMapper.infer(df)
    assert schema.timestamp == "pubdate"
    assert schema.metric != "pubdate"
    parsed = parse_datetime_series(df["pubdate"])
    assert parsed.dt.year.between(2025, 2026).all()


def test_numeric_measure_containing_shangpin_is_not_item():
    # 新房价格指数: 新建商品住宅价格指数-环比 contains 商品 but is a numeric
    # index; treating it as item_id triggered a nonsense GMV/Pareto report.
    df = pd.DataFrame({
        "日期": pd.date_range("2024-01-01", periods=36, freq="MS").astype(str),
        "城市": ["上海", "北京", "深圳"] * 12,
        "新建商品住宅价格指数-同比": [101.0 + i * 0.05 for i in range(36)],
        "新建商品住宅价格指数-环比": [100.5 + i * 0.02 for i in range(36)],
    })
    schema = SmartSchemaMapper.infer(df)
    assert schema.item_id is None
    report = run_one_click_analysis(df, dataset_name="house_price")
    assert "ecommerce" not in report.sections
