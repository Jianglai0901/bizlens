"""Regression tests from testing 64 real public datasets (UCI/Olist/OWID/...).

Each test mirrors a schema shape found in a real dataset where BizLens
previously picked the wrong column role or produced inconsistent numbers.
"""
import numpy as np
import pandas as pd

from bizlens.core.schema import SmartSchemaMapper
from bizlens.engine import run_one_click_analysis


def test_year_column_is_time_axis_not_metric():
    # seaborn flights / healthexp / datahub GDP shape
    df = pd.DataFrame({
        "year": [2020, 2021, 2022, 2023] * 10,
        "month": ["Jan", "Feb"] * 20,
        "passengers": np.arange(40, dtype=float) + 100,
    })
    s = SmartSchemaMapper.infer(df)
    assert s.timestamp == "year"
    assert s.metric == "passengers"


def test_total_bill_is_metric_not_order_id():
    # seaborn tips shape
    df = pd.DataFrame({
        "total_bill": np.linspace(10, 50, 50),
        "tip": np.linspace(1, 5, 50),
        "sex": ["Male", "Female"] * 25,
    })
    s = SmartSchemaMapper.infer(df)
    assert s.order_id is None
    assert s.metric == "total_bill"


def test_sequential_and_zip_columns_are_not_metrics():
    # Olist payments / customers shape
    df = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(60)],
        "payment_sequential": [1] * 60,
        "payment_installments": [2] * 60,
        "payment_value": np.linspace(10, 200, 60),
        "customer_zip_code_prefix": np.arange(10000, 10060),
    })
    s = SmartSchemaMapper.infer(df)
    assert s.metric == "payment_value"


def test_unit_price_times_quantity_derives_amount():
    # UCI Online Retail shape: no amount column, Quantity x UnitPrice
    df = pd.DataFrame({
        "InvoiceNo": [f"INV{i // 3}" for i in range(90)],
        "StockCode": [f"SKU{i % 5}" for i in range(90)],
        "Quantity": [2] * 90,
        "UnitPrice": [10.0 + (i % 5) for i in range(90)],
        "CustomerID": [f"C{i % 20}" for i in range(90)],
        "InvoiceDate": pd.date_range("2026-01-01", periods=90, freq="D").strftime("%Y-%m-%d"),
        "Country": ["United Kingdom"] * 90,
    })
    r = run_one_click_analysis(df, dataset_name="online-retail-like")
    assert r.schema.item_id == "StockCode"
    gmv = r.sections["ecommerce"].summary_kpis["累计总成交额(GMV)"]
    assert float(gmv.replace(",", "")) == sum(2 * (10.0 + (i % 5)) for i in range(90))


def test_pareto_shares_sum_to_100_with_missing_item():
    # Online Retail: rows with missing StockCode are dropped by groupby;
    # shares must still sum to 100% and C tier must be consistent.
    n = 200
    df = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(n)],
        "user_id": [f"u{i % 40}" for i in range(n)],
        "order_date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "product_name": [f"P{i % 30}" if i % 7 else None for i in range(n)],
        "pay_amount": np.linspace(500, 5, n),
    })
    r = run_one_click_analysis(df, dataset_name="pareto-nan-item")
    finding = " ".join(i.finding for i in r.sections["ecommerce"].insights)
    assert "C 类长尾商品 0 个（仅贡献约 1" not in finding


def test_outcome_y_beats_default_flag_as_conversion():
    # UCI bank marketing shape
    df = pd.DataFrame({
        "age": np.arange(20, 70),
        "default": ["no", "yes"] * 25,
        "balance": np.linspace(0, 5000, 50),
        "y": ["no", "yes"] * 25,
    })
    s = SmartSchemaMapper.infer(df)
    assert s.conversion_col == "y"
    assert s.metric == "balance"


def test_junk_columns_are_not_dimensions():
    # fte ahca-polls / comic-characters shape
    df = pd.DataFrame({
        "Start": pd.date_range("2026-01-01", periods=40, freq="D").strftime("%Y-%m-%d"),
        "Favor": np.linspace(30, 60, 40),
        "Url": [f"http://example.com/{i % 4}" for i in range(40)],
        "Pollster": [f"P{i % 3}" for i in range(40)],
    })
    s = SmartSchemaMapper.infer(df)
    assert "Url" not in s.dimensions
    assert "Pollster" in s.dimensions
