"""Unit tests for HTML, Markdown, Word (.docx), ZIP bundle exporters, CLI, and Streamlit UI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import zipfile

from typer.testing import CliRunner

from bizlens.cli import app
from bizlens.engine import run_one_click_analysis
from bizlens.exporters.csv_exporter import build_all_in_one_zip
from bizlens.exporters.doc_exporter import render_docx_bytes, render_markdown_report
from bizlens.exporters.html_exporter import render_html_report
from conftest import make_abtest_fixture, make_orders_fixture


def test_exporters_html_md_docx_and_zip() -> None:
    df = make_abtest_fixture()
    report = run_one_click_analysis(df, dataset_name="ab_test_export")

    html_out = render_html_report(report, offline_bundle=False)
    assert "BizLens 一键商业智能诊断报告" in html_out
    assert "plotly" in html_out.lower()

    md_out = render_markdown_report(report)
    assert "## 一、 核心商业诊断总览" in md_out
    assert "| 评估指标 |" in md_out

    docx_bytes = render_docx_bytes(report)
    assert docx_bytes[:2] == b"PK"
    assert len(docx_bytes) > 5000

    zip_bytes = build_all_in_one_zip(report, offline_html=False)
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith(".html") for n in names)
        assert any(n.endswith(".md") for n in names)
        assert any(n.endswith(".docx") for n in names)


def test_cli_analyze_command(tmp_path: Path) -> None:
    df = make_orders_fixture()
    csv_file = tmp_path / "orders_input.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8-sig")

    out_dir = tmp_path / "out_reports"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["analyze", str(csv_file), "--output", str(out_dir), "--cdn-html"],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "orders_input_interactive_report.html").exists()
    assert (out_dir / "orders_input_business_review.md").exists()
    assert (out_dir / "orders_input_business_review.docx").exists()
    assert (out_dir / "actionable_lists" / "rfm_high_value_churn_risk_users.csv").exists()


def test_streamlit_workbench_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parents[1] / "src" / "bizlens" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit UI raised exception: {at.exception}"
    assert at.session_state["lang"] == "zh"

    # Click one-click language switch button -> English
    at.button(key="lang_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["lang"] == "en"
    assert "Skill Studio" in at.title[0].value

    # Click again -> back to Simplified Chinese
    at.button(key="lang_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["lang"] == "zh"
    assert "一键智能数据分析" in at.title[0].value


def test_english_bilingual_pipeline_and_exporters() -> None:
    df = make_orders_fixture()
    report_en = run_one_click_analysis(df, dataset_name="orders_en", lang="en")
    assert report_en.lang == "en"
    assert "Data Quality" in report_en.sections["quality"].title
    assert "Champions (VIP)" in report_en.sections["ecommerce"].tables["8-Segment RFM Customer Value Summary"]["RFM Segment"].values

    html_en = render_html_report(report_en, offline_bundle=False)
    assert 'lang="en"' in html_en
    assert "BizLens Automated Analytics Report" in html_en

    md_en = render_markdown_report(report_en)
    assert "## 1. Executive Summary" in md_en
    assert "Key Finding" in md_en

