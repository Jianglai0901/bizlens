"""Tests for built-in demo data, run manifest, and mapping persistence."""

from __future__ import annotations

from bizlens.core.models import SchemaMapping
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis


def test_demo_orders_are_deterministic_and_complete() -> None:
    a = generate_demo_orders()
    b = generate_demo_orders()
    assert a.equals(b)
    assert len(a) > 5000
    report = run_one_click_analysis(a, dataset_name="demo")
    for key in ("quality", "attribution", "ecommerce", "cohort", "drivers"):
        assert key in report.sections


def test_run_manifest_records_provenance() -> None:
    report = run_one_click_analysis(generate_demo_orders(), dataset_name="demo")
    m = report.run_manifest
    assert m["row_count"] == report.row_count
    assert m["schema_mapping"]["metric"] == "pay_amount"
    assert m["data_hash_sha256_prefix"]
    assert "ecommerce" in m["modules_run"]


def test_schema_mapping_round_trip() -> None:
    schema = SchemaMapping(
        user_id="uid", timestamp="dt", metric="amt", dimensions=["region"]
    )
    restored = SchemaMapping.from_dict(schema.to_dict())
    assert restored == schema
