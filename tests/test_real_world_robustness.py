"""Regression tests from real-world dataset stress testing.

Superstore / Telco churn / Titanic exposed schema-detection gaps:
spaced and camelCase column names, churn/survived conversion columns,
day-first dates, and nonsense output on tiny or all-missing data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bizlens.core.dates import parse_datetime_series
from bizlens.core.schema import SmartSchemaMapper
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def test_spaced_and_camelcase_columns_detected() -> None:
    df = pd.DataFrame(
        {
            "Order ID": [f"O{i}" for i in range(100)],
            "Customer ID": [f"C{i % 20}" for i in range(100)],
            "Order Date": pd.date_range("2026-01-01", periods=100).strftime("%Y-%m-%d"),
            "Product Name": ["A", "B", "C", "D", "E"] * 20,
            "MonthlyCharges": np.linspace(20, 100, 100),
            "Churn": ["Yes", "No"] * 50,
        }
    )
    schema = SmartSchemaMapper.infer(df)
    assert schema.order_id == "Order ID"
    assert schema.user_id == "Customer ID"
    assert schema.item_id == "Product Name"
    assert schema.metric == "MonthlyCharges"
    assert schema.conversion_col == "Churn"


def test_dayfirst_dates_not_swapped() -> None:
    parsed = parse_datetime_series(pd.Series(["22/09/2026", "03/11/2026", "30/11/2026"]))
    assert parsed.iloc[1] == pd.Timestamp("2026-11-03")


def test_tiny_and_all_missing_data_stay_honest() -> None:
    demo = generate_demo_orders()
    tiny = run_one_click_analysis(demo.head(10), dataset_name="tiny")
    assert "ecommerce" not in tiny.sections
    nan_report = run_one_click_analysis(
        demo.assign(pay_amount=np.nan), dataset_name="nan"
    )
    assert "attribution" not in nan_report.sections
