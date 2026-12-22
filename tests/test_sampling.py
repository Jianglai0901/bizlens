import pandas as pd

from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def _big(rows=30_000):
    base = generate_demo_orders()
    reps = rows // len(base) + 1
    big = pd.concat([base] * reps, ignore_index=True).head(rows).copy()
    big["order_id"] = [f"O{i}" for i in range(len(big))]
    return big


def test_sampling_triggers_and_discloses():
    r = run_one_click_analysis(_big(), dataset_name="big", max_rows=10_000)
    assert r.row_count == 10_000
    s = r.run_manifest["sampling"]
    assert s == {
        "sampled": True,
        "original_rows": 30_000,
        "sample_rows": 10_000,
        "max_rows": 10_000,
        "seed": 42,
    }
    # Disclosure is the first insight and states the sample basis for totals.
    assert "采样" in r.all_insights[0].title
    assert "样本口径" in r.all_insights[0].finding
    assert r.sections["quality"].insights[0].title == r.all_insights[0].title


def test_sampling_reproducible():
    a = run_one_click_analysis(_big(), dataset_name="big", max_rows=10_000)
    b = run_one_click_analysis(_big(), dataset_name="big", max_rows=10_000)
    assert a.run_manifest["data_hash_sha256_prefix"] == b.run_manifest["data_hash_sha256_prefix"]
    assert a.sections["ecommerce"].summary_kpis == b.sections["ecommerce"].summary_kpis


def test_small_table_not_sampled_and_unchanged():
    df = generate_demo_orders()
    r = run_one_click_analysis(df, dataset_name="demo")
    assert r.run_manifest["sampling"]["sampled"] is False
    assert r.row_count == len(df)
    assert "采样" not in r.all_insights[0].title


def test_max_rows_none_disables_sampling():
    r = run_one_click_analysis(_big(), dataset_name="big", max_rows=None)
    assert r.row_count == 30_000
    assert r.run_manifest["sampling"]["sampled"] is False


def test_sampling_disclosure_english():
    r = run_one_click_analysis(_big(), dataset_name="big", max_rows=10_000, lang="en")
    assert "sampled" in r.all_insights[0].title.lower()
    assert "sample" in r.all_insights[0].finding.lower()
