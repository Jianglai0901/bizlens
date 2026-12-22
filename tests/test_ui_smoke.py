"""Streamlit UI smoke tests via AppTest (no network, no API key needed)."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "bizlens" / "ui" / "app.py")


def _run_app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_starts_without_exception():
    at = _run_app()
    assert not at.exception
    labels = [b.label for b in at.sidebar.button]
    assert any("演示数据" in label for label in labels)


def test_load_demo_data_produces_analysis():
    at = _run_app()
    btn = [b for b in at.sidebar.button if "演示数据" in b.label][0]
    btn.click().run()
    assert not at.exception
    assert at.session_state["demo_loaded"] is True
    # Drill-down controls and export buttons appear once data is loaded.
    assert any(k.startswith("drill_") for k in at.session_state.keys())
    assert at.download_button, "export download buttons should exist after demo load"
