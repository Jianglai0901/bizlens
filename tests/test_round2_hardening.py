"""Round-2 hardening regressions (2100-case fuzz + path testing)."""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import pytest

from bizlens.core.models import SchemaMapping
from bizlens.core.refinery import refine_path_to_dataframe
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def test_mapping_with_nonexistent_columns_degrades_not_crashes():
    df = generate_demo_orders()
    bad = SchemaMapping(metric="不存在的列", user_id="也不存在", dimensions=["channel", "幽灵列"])
    report = run_one_click_analysis(df, dataset_name="badmap", schema=bad)
    assert report.schema.metric is None
    assert report.schema.dimensions == ["channel"]
    assert "quality" in report.sections


def test_mapping_from_dict_tolerates_garbage_types():
    schema = SchemaMapping.from_dict({"metric": 123, "dimensions": "region", "user_id": None})
    assert schema.metric is None
    assert schema.dimensions == ["region"]
    with pytest.raises(ValueError):
        SchemaMapping.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_refine_tiny_valid_csv_folder(tmp_path):
    (tmp_path / "part1.csv").write_text("a,b\n1,x\n-9,y\n3,z\n", encoding="utf-8")
    (tmp_path / "readme.txt").write_text("ignore me", encoding="utf-8")
    df, _res, _name = refine_path_to_dataframe(tmp_path, treat_negative_nine_as_na=True)
    assert len(df) == 3
    assert list(df.columns)[:2] == ["a", "b"]


def test_rfm_tiny_vip_share_not_rounded_to_zero_percent():
    # Many users, a handful of champions: share < 0.05% must not print 0.0%.
    rows = []
    for u in range(4000):
        rows.append((f"O{u}", f"U{u}", "2026-11-01", "华东", "搜索", "A", 100.0))
    for j in range(30):
        rows.append((f"V{j}", "VIP1", "2026-11-28", "华东", "搜索", "A", 5000.0))
    df = pd.DataFrame(
        rows,
        columns=["order_id", "user_id", "order_date", "region", "channel", "product_name", "pay_amount"],
    )
    report = run_one_click_analysis(df, dataset_name="tiny_vip")
    text = " ".join(i.finding for i in report.all_insights)
    assert "0.0% 的人数" not in text


def test_llm_skill_generation_requires_api_key():
    from bizlens.skills.manager import SkillManager

    mgr = SkillManager()
    with pytest.raises(ValueError, match="API Key"):
        mgr.generate_skill_with_ai(user_goal="test", api_key="  ")
