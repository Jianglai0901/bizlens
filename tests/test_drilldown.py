"""Tests for drill-down filtering semantics."""

from __future__ import annotations

import pandas as pd

from bizlens.core.drilldown import apply_drilldown_filters
from bizlens.demo import generate_demo_orders


def test_value_filter_and_empty_selection() -> None:
    df = generate_demo_orders()
    only_live = apply_drilldown_filters(df, {"channel": ["直播间"]})
    assert set(only_live["channel"]) == {"直播间"}
    assert len(only_live) < len(df)
    # Empty selection means no restriction.
    assert len(apply_drilldown_filters(df, {"channel": []})) == len(df)


def test_date_range_is_inclusive() -> None:
    df = generate_demo_orders()
    nov = apply_drilldown_filters(df, {}, "order_date", "2026-11-01", "2026-11-30")
    assert nov["order_date"].min() >= "2026-11-01"
    assert nov["order_date"].max() <= "2026-11-30"
    assert 0 < len(nov) < len(df)


def test_combined_filters() -> None:
    df = generate_demo_orders()
    out = apply_drilldown_filters(
        df, {"region": ["华东"]}, "order_date", "2026-11-15", "2026-11-30"
    )
    assert set(out["region"]) == {"华东"}
    assert out["order_date"].min() >= "2026-11-15"
