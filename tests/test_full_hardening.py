"""Regression tests from the 2,280-case full-spectrum fuzz run."""
import numpy as np
import pandas as pd

from bizlens.core.loader import load_dataset
from bizlens.engine import run_one_click_analysis


def _orders(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "order_id": [f"O{i}" for i in range(n)],
        "user_id": [f"U{i % 80}" for i in range(n)],
        "order_date": pd.to_datetime(
            rng.choice(pd.date_range("2026-01-01", periods=90), n)
        ).strftime("%Y-%m-%d"),
        "region": rng.choice(["华东", "华南"], n),
        "channel": rng.choice(["搜索", "直播"], n),
        "product_name": rng.choice([f"P{i}" for i in range(10)], n),
        "pay_amount": np.round(rng.lognormal(5.5, 0.6, n), 2),
    })


def _all_text(report):
    return " ".join(
        f"{i.title} {i.finding} {i.root_cause} {i.action}" for i in report.all_insights
    )


def test_empty_frame_no_crash():
    r = run_one_click_analysis(pd.DataFrame(), dataset_name="empty")
    assert "quality" in r.sections


def test_duplicate_columns_and_list_cells_and_categorical():
    df = _orders()
    df["region"] = pd.Categorical(df["region"])
    df["tags"] = [["a", "b"]] * len(df)
    dup = pd.concat([df, df[["pay_amount"]]], axis=1)
    r = run_one_click_analysis(dup, dataset_name="dup")
    assert r.sections


def test_inf_and_currency_strings_sanitized():
    df = _orders()
    df.loc[0, "pay_amount"] = np.inf
    df.loc[1, "pay_amount"] = -np.inf
    r = run_one_click_analysis(df, dataset_name="inf")
    assert "inf" not in _all_text(r) and "nan%" not in _all_text(r)

    df2 = _orders()
    df2["pay_amount"] = [f"¥{x:,.2f}" for x in df2["pay_amount"]]
    r2 = run_one_click_analysis(df2, dataset_name="currency")
    assert r2.schema.metric == "pay_amount"
    assert "ecommerce" in r2.sections


def test_blank_string_numeric_column_converted():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
        "tenure": rng.integers(0, 72, n),
        "MonthlyCharges": np.round(rng.uniform(20, 120, n), 2),
        "TotalCharges": [" 1234.50"] * (n - 10) + [" "] * 10,
        "Churn": rng.choice(["Yes", "No"], n),
    })
    r = run_one_click_analysis(df, dataset_name="telco-like")
    assert r.schema.metric in ("MonthlyCharges", "TotalCharges")
    assert "drivers" in r.sections  # numeric drivers ran on converted charges


def test_refunds_reported_not_silent():
    df = _orders(400)
    df.loc[:39, "pay_amount"] = -100.0
    r = run_one_click_analysis(df, dataset_name="refund")
    assert "退款" in _all_text(r)
    assert any("退款" in k for k in r.sections["ecommerce"].summary_kpis)


def test_ab_zero_variance_no_nan_p():
    n = 400
    df = pd.DataFrame({
        "user_id": [f"U{i}" for i in range(n)],
        "ab_group": ["control"] * 200 + ["treatment"] * 200,
        "converted": [0] * n,
        "revenue": [0.0] * n,
    })
    r = run_one_click_analysis(df, dataset_name="ab0")
    text = _all_text(r)
    assert "p=nan" not in text and "p=0," not in text and "p=0)" not in text


def test_funnel_unknown_event_and_over100_guard():
    rng = np.random.default_rng(2)
    rows = []
    for u in range(500):
        rows.append((f"U{u}", "首页浏览", rng.choice(["iOS", "Android"])))
        if u < 300:
            rows.append((f"U{u}", "加入购物车", rng.choice(["iOS", "Android"])))
        if u < 100:
            rows.append((f"U{u}", "完成支付", rng.choice(["iOS", "Android"])))
    rows.append(("U0", "未知埋点XYZ", "iOS"))
    df = pd.DataFrame(rows, columns=["user_id", "event_type", "device"])
    df["event_time"] = "2026-06-01"
    df["pay_amount"] = 0.0
    r = run_one_click_analysis(df, dataset_name="funnel")
    kpi = r.sections["funnel"].summary_kpis["端到端总转化率"]
    assert kpi == "20.00%"


def test_semicolon_csv_loader(tmp_path):
    df = _orders(50)
    path = tmp_path / "semi.csv"
    path.write_text(df.to_csv(index=False, sep=";"), encoding="utf-8")
    loaded, _ = load_dataset(path)
    assert loaded.shape[1] == df.shape[1]


def test_noise_driver_wording_honest():
    rng = np.random.default_rng(5)
    n = 800
    df = pd.DataFrame({f"noise_{i}": rng.normal(0, 1, n) for i in range(40)})
    df["pay_amount"] = rng.lognormal(5.5, 0.6, n)
    df["region"] = rng.choice(["A", "B"], n)
    r = run_one_click_analysis(df, dataset_name="noise")
    text = _all_text(r)
    assert "噪声" in text or "关联最强" not in text
