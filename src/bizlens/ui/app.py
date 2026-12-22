"""Streamlit One-Click Business Intelligence, Data Refinery & AI Skill Studio (Bilingual zh/en)."""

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
from bizlens.ui.common import (
    UCI_14_HEART_COLS,
    _activate_analysis,
    _activate_analysis_from_refinery,
    _cached_inspect_raw_files,
    _clear_saved_ai_config,
    _clear_uploaded_files,
    _fill_saved_ai_config,
    _opt_select,
    _render_insight_card,
    _reopen_refinery,
    _switch_to_analytics_with_skill,
    _to_excel_bytes,
    _to_parquet_bytes,
    _toggle_language,
)
from bizlens.ui.common import init_session_state
from bizlens.ui.results import render_results
from bizlens.ui.sidebar import render_sidebar
from bizlens.ui.skill_studio import render_skill_studio
from bizlens.ui.workbench import render_workbench

st.set_page_config(
    page_title="BizLens | Automated Business Analytics & Skill Studio",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)


init_session_state()


lang = st.session_state["lang"]
skill_mgr = SkillManager()
all_skills = skill_mgr.list_skills()
skills_by_id: dict[str, AnalysisSkill] = {s.skill_id: s for s in all_skills}

# ----------------------------------------------------------------------
# Top Header Row + One-Click Language Toggle & Bilingual Settings Popover
# ----------------------------------------------------------------------
hdr_left, hdr_lang, hdr_cfg = st.columns([4.8, 1.0, 1.0], vertical_alignment="center")
with hdr_left:
    st.title(
        tr(
            lang,
            ":material/analytics: BizLens 一键智能数据分析与 Skill 工坊",
            ":material/analytics: BizLens Analytics & AI Skill Studio",
        )
    )
with hdr_lang:
    st.button(
        tr(lang, "English", "简体中文"),
        key="lang_toggle_btn",
        icon=":material/translate:",
        on_click=_toggle_language,
        width="stretch",
        help=tr(
            lang,
            "一键切换全站界面、图表与导出报告为英文 (Switch to English)",
            "Switch all UI, charts, and exported reports to Simplified Chinese (切换为中文)",
        ),
    )
with hdr_cfg:
    with st.popover(
        tr(lang, "设置", "Settings"),
        icon=":material/settings:",
        width="stretch",
    ):
        st.caption(tr(lang, "工作台运行与缓存管理", "Workspace Runtime & Cache"))
        if st.button(
            tr(lang, "重新运行分析", "Rerun Analysis"),
            key="settings_rerun_btn",
            icon=":material/refresh:",
            width="stretch",
        ):
            st.rerun()
        if st.button(
            tr(lang, "清除数据缓存", "Clear Cache"),
            key="settings_clear_cache_btn",
            icon=":material/cleaning_services:",
            width="stretch",
        ):
            st.cache_data.clear()
            st.toast(tr(lang, "已清除全部数据缓存", "Cache cleared"))
        st.button(
            tr(lang, "重置工作台", "Reset Workspace"),
            key="settings_reset_btn",
            icon=":material/restart_alt:",
            on_click=_clear_uploaded_files,
            width="stretch",
        )

# Top-level Workspace Mode Selector (Analytics vs Skill Studio)
workspace_mode = st.segmented_control(
    tr(lang, "切换功能区", "Workspace View"),
    options=["analytics", "skills"],
    format_func=lambda m: (
        tr(lang, "📊 数据分析工作台", "📊 Analytics Workbench")
        if m == "analytics"
        else tr(lang, "🧠 Skill 技能工坊 (AI 自动配置与管理)", "🧠 AI Skill Studio (Build & Manage Skills)")
    ),
    key="workspace_mode",
    label_visibility="collapsed",
)
if workspace_mode is None:
    workspace_mode = "analytics"


_sidebar = render_sidebar(lang, all_skills, skills_by_id)
uploaded_files = _sidebar["uploaded_files"]
selected_skill_id = _sidebar["selected_skill_id"]
active_skill = _sidebar["active_skill"]

if workspace_mode == "skills":
    render_skill_studio(lang, skill_mgr, all_skills)
    st.stop()

_ctx = render_workbench(lang, uploaded_files, active_skill, _sidebar["uploader_key"], selected_skill_id)
render_results(
    lang,
    _ctx,
    active_skill,
    selected_skill_id,
    _sidebar["llm_base_url"],
    _sidebar["llm_model"],
    _sidebar["llm_api_key"],
    _sidebar["llm_ctx"],
)
