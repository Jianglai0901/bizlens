"""Shared UI helpers, session-state init and callbacks (split from app.py, logic unchanged)."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
import streamlit as st

from bizlens.core.drilldown import apply_drilldown_filters
from bizlens.core.i18n import tr
from bizlens.core.local_config import (
    DEFAULT_AI_CONFIG,
    delete_ai_config,
    get_ai_config_path,
    has_saved_ai_config,
    load_ai_config,
    save_ai_config,
)
from bizlens.core.models import InsightCard, SchemaMapping
from bizlens.core.refinery import (
    RawFileInput,
    RefineryResult,
    SmartDataRefinery,
    sanitize_dataframe_for_office,
)
from bizlens.core.schema import SmartSchemaMapper, order_funnel_stages
from bizlens.demo import generate_demo_orders
from bizlens.engine import run_one_click_analysis
from bizlens.exporters.csv_exporter import build_all_in_one_zip
from bizlens.exporters.doc_exporter import render_docx_bytes, render_markdown_report
from bizlens.exporters.html_exporter import render_html_report
from bizlens.insights.ai_analyst import AIAnalysisTurn, ask_ai_data_analyst
from bizlens.insights.llm_advisor import (
    build_offline_executive_summary,
    generate_llm_advisor_narrative,
)
from bizlens.skills.manager import AnalysisSkill, SkillManager, slugify_skill_id

UCI_14_HEART_COLS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target_num",
]


def init_session_state() -> None:
    # Initialize session state cleanly
    st.session_state.setdefault("lang", "zh")
    st.session_state.setdefault("workspace_mode", "analytics")
    st.session_state.setdefault("uploader_nonce", 0)
    st.session_state.setdefault("active_analysis_sig", None)
    st.session_state.setdefault("refinery_collapsed_sig", None)
    st.session_state.setdefault("selected_skill_id", "__none__")
    st.session_state.setdefault("last_dataset_columns", [])

    # Apply any deferred skill selection BEFORE sidebar widgets are instantiated
    if "pending_select_skill_id" in st.session_state:
        _pending_sid = st.session_state.pop("pending_select_skill_id")
        st.session_state["selected_skill_id"] = _pending_sid
        if _pending_sid != "__none__":
            st.session_state["skill_editor_pick"] = _pending_sid

    # Auto-hydrate AI config from local disk (~/.bizlens/ai_config.json) on fresh browser refresh
    _saved_ai_cfg = load_ai_config()
    st.session_state.setdefault("llm_base_url_input", _saved_ai_cfg["base_url"])
    st.session_state.setdefault("llm_model_input", _saved_ai_cfg["model"])
    st.session_state.setdefault("llm_api_key_input", _saved_ai_cfg["api_key"])
    st.session_state.setdefault("llm_ctx_input", _saved_ai_cfg["context"])



def _fill_saved_ai_config() -> None:
    cfg = load_ai_config()
    st.session_state["llm_base_url_input"] = cfg["base_url"]
    st.session_state["llm_model_input"] = cfg["model"]
    st.session_state["llm_api_key_input"] = cfg["api_key"]
    st.session_state["llm_ctx_input"] = cfg["context"]


def _clear_saved_ai_config() -> None:
    delete_ai_config()
    st.session_state["llm_base_url_input"] = DEFAULT_AI_CONFIG["base_url"]
    st.session_state["llm_model_input"] = DEFAULT_AI_CONFIG["model"]
    st.session_state["llm_api_key_input"] = ""
    st.session_state["llm_ctx_input"] = ""


def _toggle_language() -> None:
    st.session_state["lang"] = "en" if st.session_state.get("lang", "zh") == "zh" else "zh"


def _clear_uploaded_files() -> None:
    st.session_state["demo_loaded"] = False
    st.session_state["uploader_nonce"] += 1
    st.session_state["active_analysis_sig"] = None
    st.session_state["refinery_collapsed_sig"] = None
    st.session_state["last_dataset_columns"] = []


def _activate_analysis_from_refinery(sig: str) -> None:
    st.session_state["refinery_collapsed_sig"] = sig
    st.session_state["active_analysis_sig"] = sig


def _activate_analysis(sig: str) -> None:
    st.session_state["active_analysis_sig"] = sig


def _reopen_refinery() -> None:
    st.session_state["refinery_collapsed_sig"] = None


def _switch_to_analytics_with_skill(skill_id: str) -> None:
    st.session_state["selected_skill_id"] = skill_id
    st.session_state["workspace_mode"] = "analytics"


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_inspect_raw_files(
    file_tuples: tuple[tuple[str, bytes], ...],
    _refinery_version: int = 2,
) -> RefineryResult:
    inputs = [RawFileInput(name=n, content=b) for n, b in file_tuples]
    return SmartDataRefinery.inspect_files(inputs)


@st.cache_data(show_spinner=False, max_entries=16)
def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    safe_df = sanitize_dataframe_for_office(df)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        safe_df.to_excel(writer, index=False, sheet_name="cleaned_data")
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=16)
def _to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _render_insight_card(ic: InsightCard, lang: str) -> None:
    headline = f"[{ic.module}] {ic.title}"
    body = (
        f"- **{tr(lang, '核心表现', 'Key Finding')}**: {ic.finding}\n"
        f"- **{tr(lang, '归因诊断', 'Root Cause')}**: {ic.root_cause}\n"
        f"- **{tr(lang, '落地建议', 'Recommended Action')}**: {ic.action}"
    )
    if ic.severity == "critical":
        st.error(body, title=headline, icon=":material/error:")
    elif ic.severity == "warning":
        st.warning(body, title=headline, icon=":material/warning:")
    elif ic.severity == "success":
        st.success(body, title=headline, icon=":material/check_circle:")
    else:
        st.info(body, title=headline, icon=":material/lightbulb:")


def _opt_select(
    label: str,
    options: list[str],
    default_val: str | None,
    key: str,
    lang: str,
) -> str | None:
    none_label = tr(lang, "(不指定)", "(None)")
    choices = [none_label] + options
    idx = choices.index(default_val) if (default_val in options) else 0
    picked = st.selectbox(label, choices, index=idx, key=key)
    return None if picked == none_label else picked

