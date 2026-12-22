"""Upgrade step 4: anomaly detection, configurable funnel dictionary, RFM thresholds."""

import numpy as np
import pandas as pd

from bizlens.core.anomaly import detect_anomalies
from bizlens.core.schema import order_funnel_stages
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def test_anomaly_detects_known_spike_and_drop():
    rng = np.random.default_rng(7)
    s = pd.Series(rng.normal(1000, 40, 40), index=[f"2026-W{i:02d}" for i in range(40)])
    s.iloc[30] = 2600
    s.iloc[35] = 250
    found = {a["period"] for a in detect_anomalies(s)}
    assert "2026-W30" in found and "2026-W35" in found


def test_anomaly_stationary_false_positive_rate_low():
    rng = np.random.default_rng(11)
    flags = points = 0
    for _ in range(60):
        s = pd.Series(rng.normal(1000, 80, 52))
        flags += len(detect_anomalies(s))
        points += 52
    assert flags / points < 0.02


def test_anomaly_short_series_never_judged():
    assert detect_anomalies(pd.Series([100, 100, 100, 5000, 100])) == []
    assert detect_anomalies(pd.Series([100.0] * 20)) == []


def test_demo_anomaly_names_collapsing_channel():
    r = run_one_click_analysis(generate_demo_orders(), dataset_name="demo")
    at = r.sections["attribution"]
    tables = [t for name, t in at.tables.items() if "异常" in name]
    assert tables, "demo should produce an anomaly table"
    scopes = " ".join(tables[0].iloc[:, 0].astype(str))
    assert "直播" in scopes


def test_funnel_custom_dictionary_medical():
    rows = []
    stages = ["挂号", "候诊", "就诊", "检查", "缴费取药"]
    rng = np.random.default_rng(3)
    reached = np.ones(500, bool)
    for i, stage in enumerate(stages):
        if i:
            reached = reached & (rng.random(500) < 0.7)
        for u in np.where(reached)[0]:
            rows.append((f"U{u}", "2026-06-01", stage, 0.0))
    df = pd.DataFrame(rows, columns=["user_id", "event_time", "event_type", "pay_amount"])
    custom = [["挂号"], ["候诊"], ["就诊"], ["检查"], ["缴费", "取药"]]
    assert order_funnel_stages(df, "event_type", "user_id", stage_keywords=custom) == stages
    r = run_one_click_analysis(df, dataset_name="medical", funnel_stage_keywords=custom)
    assert r.schema.funnel_stages == stages


def test_funnel_default_dictionary_unchanged():
    df = pd.DataFrame(
        {
            "user_id": ["U1"] * 5,
            "event_type": ["完成支付", "首页浏览", "加入购物车", "商品详情", "提交订单"],
        }
    )
    assert order_funnel_stages(df, "event_type", "user_id") == [
        "首页浏览", "商品详情", "加入购物车", "提交订单", "完成支付",
    ]


def test_rfm_thresholds_published_and_consistent():
    df = generate_demo_orders()
    r = run_one_click_analysis(df, dataset_name="demo")
    ec = r.sections["ecommerce"]
    tbl = next(t for name, t in ec.tables.items() if "阈值" in name)
    assert len(tbl) == 3
    # Independent recomputation of the M threshold (median user spend).
    user_spend = df.groupby("user_id").pay_amount.sum()
    m_row = tbl[tbl.iloc[:, 0].str.contains("M ")].iloc[0]
    assert abs(float(m_row.iloc[1]) - float(user_spend.median())) < 0.01
