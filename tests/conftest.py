"""Pytest test-only DataFrame builders (production package ships zero demo datasets)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_orders_fixture(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_users = 300
    users = [f"U{1000 + i}" for i in range(n_users)]
    products = [f"SKU_{i:02d}" for i in range(10)]
    prod_p = np.array([0.32, 0.24, 0.18, 0.08, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015])
    regions = ["华东", "华南", "华北"]
    channels = ["直播", "搜索", "私域"]
    months = pd.date_range("2026-06-01", periods=5, freq="MS")

    rows: list[dict] = []
    oid = 1
    for u_i, uid in enumerate(users):
        reg = regions[u_i % 3]
        ch = channels[u_i % 3]
        # First 60 users only buy in months 0..1 (dormant VIPs -> churn risk)
        m_pool = [0, 1] if u_i < 60 else [0, 1, 2, 3, 4]
        n_ord = 4 if u_i < 60 else int(rng.integers(1, 5))
        for _ in range(n_ord):
            m_idx = int(rng.choice(m_pool))
            dt = months[m_idx] + pd.Timedelta(days=int(rng.integers(0, 25)))
            sku = str(rng.choice(products, p=prod_p))
            amt = round(float(rng.uniform(120, 600)) * (1.4 if u_i < 60 else 1.0), 2)
            rows.append(
                {
                    "order_id": f"ORD{oid}",
                    "user_id": uid,
                    "order_date": dt.strftime("%Y-%m-%d"),
                    "region": reg,
                    "channel": ch,
                    "product_name": sku,
                    "pay_amount": amt,
                }
            )
            oid += 1
    return pd.DataFrame(rows)


def make_funnel_events_fixture(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stages = ["首页浏览", "商品详情", "加入购物车", "提交订单", "完成支付"]
    probs = [1.0, 0.80, 0.70, 0.30, 0.85]  # Bottleneck at 加入购物车 -> 提交订单 (0.30)
    base_dt = pd.Timestamp("2026-10-01")
    rows: list[dict] = []

    for i in range(600):
        uid = f"USR{i}"
        dev = "Android" if i % 2 == 0 else "iOS"
        for week in (0, 1) if i % 3 == 0 else (0,):
            t0 = base_dt + pd.Timedelta(days=week * 7 + (i % 6))
            for s_idx, st_name in enumerate(stages):
                if rng.random() > probs[s_idx]:
                    break
                rows.append(
                    {
                        "user_id": uid,
                        "event_time": (t0 + pd.Timedelta(minutes=s_idx)).strftime("%Y-%m-%d %H:%M:%S"),
                        "event_type": st_name,
                        "device": dev,
                        "pay_amount": 150.0 if s_idx == 4 else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def make_abtest_fixture(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2000
    groups = ["control"] * (n // 2) + ["treatment"] * (n // 2)
    rows: list[dict] = []
    for i, g in enumerate(groups):
        cvr = 0.18 if g == "treatment" else 0.10
        conv = int(rng.random() < cvr)
        rev = round(float(rng.uniform(80, 200)), 2) if conv else 0.0
        rows.append(
            {
                "user_id": f"EXP{i}",
                "exp_date": "2026-11-01",
                "ab_group": g,
                "device": "iOS" if i % 2 == 0 else "Android",
                "converted": conv,
                "revenue": rev,
            }
        )
    return pd.DataFrame(rows)
