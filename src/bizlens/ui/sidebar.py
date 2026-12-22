"""Sidebar: data ingestion + AI API & active Skill selection (split from app.py)."""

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


def render_sidebar(lang, all_skills, skills_by_id):
    # ----------------------------------------------------------------------
    # Sidebar: File Upload & One-Click Clear + AI & Active Skill Selection
    # ----------------------------------------------------------------------
    st.sidebar.header(tr(lang, "1. 数据文件接入", "1. Data Ingestion"))
    uploader_key = f"raw_uploader_{st.session_state['uploader_nonce']}"
    uploaded_files = st.sidebar.file_uploader(
        tr(
            lang,
            "上传标准表格或原始数据集文件（支持多文件/压缩包）",
            "Upload tabular files or raw dataset archives (multi-file / .zip)",
        ),
        type=None,
        accept_multiple_files=True,
        key=uploader_key,
        help=tr(
            lang,
            "可直接上传单个 CSV / Excel / Parquet 标准文件，也可把 UCI 原始 .zip 或解压后的 .data、.names 等多文件一次性全选拖入。",
            "Upload clean CSV / Excel / Parquet files, or drag an entire UCI .zip archive / folder of .data and .names files at once.",
        ),
    )
    st.sidebar.button(
        tr(lang, "一键清空上传列表", "Clear All Uploaded Files"),
        icon=":material/delete:",
        on_click=_clear_uploaded_files,
        width="stretch",
        disabled=(not uploaded_files),
        help=tr(
            lang,
            "一键清空上方所有已上传或误选的文件并重置分析状态",
            "Remove all uploaded files and reset the current analysis session in one click",
        ),
    )

    if st.sidebar.button(
        tr(lang, "一键加载内置电商演示数据", "Load Built-in Ecommerce Demo Data"),
        icon=":material/play_circle:",
        width="stretch",
        help=tr(
            lang,
            "无需准备文件：加载可复现的合成电商订单（90 天，含直播渠道异动故事）直接体验完整分析。",
            "No file needed: load reproducible synthetic ecommerce orders (90 days, with a live-channel anomaly story).",
        ),
    ):
        st.session_state["demo_loaded"] = True

    st.sidebar.divider()
    st.sidebar.header(tr(lang, "2. AI 接口与分析 Skill", "2. AI API & Active Skill"))

    skill_options = ["__none__"] + [s.skill_id for s in all_skills]
    if st.session_state["selected_skill_id"] not in skill_options:
        st.session_state["selected_skill_id"] = "__none__"

    selected_skill_id = st.sidebar.selectbox(
        tr(lang, "当前挂载的分析 Skill", "Active Analysis Skill"),
        options=skill_options,
        format_func=lambda sid: (
            tr(lang, "(通用默认策略 — 不挂载专属 Skill)", "(Default General Strategy)")
            if sid == "__none__"
            else f"🧠 {skills_by_id[sid].name}"
        ),
        key="selected_skill_id",
    )
    active_skill: AnalysisSkill | None = skills_by_id.get(selected_skill_id)
    if active_skill is not None:
        st.sidebar.caption(f"**{active_skill.domain}**：{active_skill.description}")

    with st.sidebar.expander(
        tr(lang, "配置 AI 模型接口 (OpenAI / DeepSeek 兼容)", "Configure AI API (OpenAI / DeepSeek)"),
        expanded=False,
    ):
        llm_base_url = st.text_input(
            tr(lang, "接口 Base URL", "API Base URL"),
            key="llm_base_url_input",
        )
        llm_model = st.text_input(
            tr(lang, "模型名称", "Model Name"),
            key="llm_model_input",
        )
        llm_api_key = st.text_input(
            "API Key",
            type="password",
            placeholder="sk-...",
            key="llm_api_key_input",
        )
        llm_ctx = st.text_area(
            tr(lang, "补充业务或数据背景（可选）", "Additional Business Context (Optional)"),
            placeholder=tr(
                lang,
                "例如：重点分析不同群体的异常风险或近期核心转化下跌原因...",
                "e.g., Focus on key risk drivers or recent conversion decline...",
            ),
            key="llm_ctx_input",
        )

        cfg_b1, cfg_b2 = st.columns(2)
        with cfg_b1:
            if st.button(
                tr(lang, "保存到本地", "Save Locally"),
                key="save_ai_cfg_btn",
                type="primary",
                icon=":material/save:",
                width="stretch",
                help=tr(
                    lang,
                    f"安全保存至 {get_ai_config_path()}（位于项目仓库外，不会误提交到 GitHub），下次刷新自动载入",
                    f"Saved safely to {get_ai_config_path()} (outside Git repo); auto-loaded on future refreshes",
                ),
            ):
                save_ai_config(
                    base_url=llm_base_url,
                    model=llm_model,
                    api_key=llm_api_key,
                    context=llm_ctx,
                )
                st.toast(tr(lang, "已保存 AI 接口配置到本地，刷新页面不丢失！", "AI config saved locally!"))
        with cfg_b2:
            st.button(
                tr(lang, "一键填入", "Auto-Fill"),
                key="load_ai_cfg_btn",
                icon=":material/bolt:",
                on_click=_fill_saved_ai_config,
                disabled=(not has_saved_ai_config()),
                width="stretch",
                help=tr(lang, "从本地配置文件一键回填已保存的接口地址与 API Key", "One-click fill from locally saved AI config"),
            )

        if has_saved_ai_config():
            st.button(
                tr(lang, "删除本地已存配置", "Delete Saved Local Config"),
                key="del_ai_cfg_btn",
                icon=":material/delete:",
                on_click=_clear_saved_ai_config,
                width="stretch",
            )
            st.caption(
                tr(
                    lang,
                    f"本地配置已启用：`{get_ai_config_path()}`（安全存于仓库外）",
                    f"Saved locally at `{get_ai_config_path()}` (outside Git repo)",
                )
            )

    return {
        "uploaded_files": uploaded_files,
        "uploader_key": uploader_key,
        "selected_skill_id": selected_skill_id,
        "active_skill": active_skill,
        "llm_base_url": llm_base_url,
        "llm_model": llm_model,
        "llm_api_key": llm_api_key,
        "llm_ctx": llm_ctx,
    }
