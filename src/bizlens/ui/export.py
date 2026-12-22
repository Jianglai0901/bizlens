"""Report export download row (split from app.py, logic unchanged)."""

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


def render_export_downloads(lang, report, dataset_name):
    offline_html = st.checkbox(
        tr(
            lang,
            "HTML 内嵌离线 Plotly（断网可看，约 4.8MB；取消则走 CDN，文件小很多但需联网）",
            "Embed offline Plotly in HTML (~4.8MB, works offline; uncheck for CDN, much smaller but needs internet)",
        ),
        value=True,
        key="offline_html_toggle",
    )
    dl_c1, dl_c2, dl_c3, dl_c4, dl_c5 = st.columns([1.4, 1.15, 1.15, 1.15, 1.45])
    with dl_c1:
        st.download_button(
            tr(lang, "一键下载全套交付包 (.zip)", "Download Full Bundle (.zip)"),
            data=build_all_in_one_zip(report, offline_html=offline_html),
            file_name=f"{dataset_name}_BizLens_Full_Deliverables_{lang}.zip",
            mime="application/zip",
            type="primary",
            icon=":material/folder_zip:",
            width="stretch",
        )
    with dl_c2:
        st.download_button(
            tr(lang, "导出离线 HTML", "Interactive HTML"),
            data=render_html_report(report, offline_bundle=offline_html).encode("utf-8"),
            file_name=f"{dataset_name}_interactive_report_{lang}.html",
            mime="text/html",
            icon=":material/html:",
            width="stretch",
        )
    with dl_c3:
        st.download_button(
            tr(lang, "导出 Word (.docx)", "Word (.docx)"),
            data=render_docx_bytes(report),
            file_name=f"{dataset_name}_business_review_{lang}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            icon=":material/description:",
            width="stretch",
        )
    with dl_c4:
        st.download_button(
            tr(lang, "导出 Markdown", "Markdown (.md)"),
            data=render_markdown_report(report).encode("utf-8"),
            file_name=f"{dataset_name}_business_review_{lang}.md",
            mime="text/markdown",
            icon=":material/markdown:",
            width="stretch",
        )
    return dl_c5
