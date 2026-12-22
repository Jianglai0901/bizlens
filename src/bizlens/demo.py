"""Built-in deterministic demo dataset for zero-setup evaluation.

The synthetic ecommerce orders embed a deliberate story so every engine has
something real to find: a live-streaming channel whose order volume and
basket size drop in the final two weeks (attribution), repeat buyers with
different recency (RFM / cohort), and a long-tail product mix (Pareto).
Same seed -> identical data, so demo conclusions are reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS = ["华东", "华南", "华北", "西南", "华中"]
CHANNELS = ["自然搜索", "直播间", "信息流广告", "老客复购"]
PRODUCTS = [
    "无线耳机", "机械键盘", "人体工学椅", "显示器支架", "USB-C扩展坞",
    "降噪耳罩", "笔记本支架", "移动电源", "智能手表表带", "桌面收纳盒",
    "蓝牙音箱", "电竞鼠标", "护眼台灯", "保温杯", "双肩包",
]
_PRODUCT_BASE_PRICE = np.array(
    [399, 549, 1299, 189, 329, 159, 129, 199, 89, 69, 459, 299, 249, 119, 359],
    dtype=float,
)
_PRODUCT_WEIGHTS = np.array(
    [0.16, 0.11, 0.05, 0.07, 0.09, 0.05, 0.06, 0.08, 0.04, 0.03,
     0.07, 0.08, 0.05, 0.03, 0.03]
)
_PRODUCT_WEIGHTS = _PRODUCT_WEIGHTS / _PRODUCT_WEIGHTS.sum()


def generate_demo_orders(seed: int = 42, days: int = 90, n_users: int = 1800) -> pd.DataFrame:
    """Return a reproducible synthetic ecommerce order table."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2026-11-30")
    dates = pd.date_range(end=end, periods=days, freq="D")

    # Per-user loyalty: a minority of heavy repeat buyers drives RFM spread.
    user_weight = rng.gamma(shape=1.2, scale=1.0, size=n_users)
    user_weight = user_weight / user_weight.sum()
    user_region = rng.choice(REGIONS, size=n_users, p=[0.34, 0.26, 0.18, 0.12, 0.10])
    user_channel = rng.choice(CHANNELS, size=n_users, p=[0.38, 0.27, 0.20, 0.15])

    rows: list[dict] = []
    order_seq = 0
    for day_idx, date in enumerate(dates):
        weekday_factor = 1.25 if date.weekday() >= 5 else 1.0
        growth = 1.0 + 0.002 * day_idx
        n_orders = int(rng.poisson(68 * weekday_factor * growth))
        # Story: live-streaming traffic collapses in the final 14 days.
        live_collapse = day_idx >= days - 14
        for _ in range(n_orders):
            user_idx = int(rng.choice(n_users, p=user_weight))
            channel = user_channel[user_idx]
            if live_collapse and channel == "直播间" and rng.random() < 0.55:
                continue  # lost live-streaming orders
            product_idx = int(rng.choice(len(PRODUCTS), p=_PRODUCT_WEIGHTS))
            base = _PRODUCT_BASE_PRICE[product_idx]
            channel_factor = {"自然搜索": 1.0, "直播间": 0.82, "信息流广告": 0.94, "老客复购": 1.12}[channel]
            if live_collapse and channel == "直播间":
                channel_factor *= 0.85
            amount = float(np.round(base * channel_factor * rng.lognormal(0, 0.18), 2))
            order_seq += 1
            rows.append(
                {
                    "order_id": f"ORD{order_seq:06d}",
                    "user_id": f"U{user_idx + 1:05d}",
                    "order_date": date.strftime("%Y-%m-%d"),
                    "region": user_region[user_idx],
                    "channel": channel,
                    "product_name": PRODUCTS[product_idx],
                    "pay_amount": amount,
                }
            )
    return pd.DataFrame(rows).sort_values(["order_date", "order_id"]).reset_index(drop=True)
