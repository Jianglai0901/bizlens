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

st.set_page_config(
    page_title="BizLens | Automated Business Analytics & Skill Studio",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

# ======================================================================
# VIEW A: SKILL STUDIO (AI Skill Generator + Local Skill Editor)
# ======================================================================
if workspace_mode == "skills":
    st.subheader(
        tr(
            lang,
            ":material/auto_awesome: 第一步：用 AI 一键生成并配置你的专属分析 Skill",
            ":material/auto_awesome: Step 1: Build & Configure a Custom Skill with AI",
        )
    )
    with st.container(border=True):
        current_cols: list[str] = st.session_state.get("last_dataset_columns", [])
        if current_cols:
            st.success(
                tr(
                    lang,
                    f"已自动感知当前上传数据表的 {len(current_cols)} 个字段（`{', '.join(current_cols[:10])}{'...' if len(current_cols) > 10 else ''}`），AI 生成 Skill 时将自动绑定对应列名！",
                    f"Detected {len(current_cols)} columns from your loaded dataset (`{', '.join(current_cols[:10])}{'...' if len(current_cols) > 10 else ''}`); AI will tailor column hints automatically!",
                ),
                icon=":material/link:",
            )
        else:
            st.caption(
                tr(
                    lang,
                    "提示：先在左侧上传数据表再生成 Skill，AI 可以直接结合你的真实列名来定制指标与分析清单；也可以直接按行业描述生成通用 Skill。",
                    "Tip: Upload a dataset on the left first so AI can tailor the Skill to your exact column names, or describe any domain workflow below.",
                )
            )

        ai_goal = st.text_area(
            tr(
                lang,
                "描述你想打造的专属分析 Skill（角色、关注指标、行业红线与报告风格）",
                "Describe the custom analysis Skill you want AI to build (role, KPIs, red-lines, report style)",
            ),
            placeholder=tr(
                lang,
                "例如：帮我配置一个心血管临床数据分析 Skill，重点检查缺失率、不同地区(source_dataset)与胸痛类型(cp)对患病程度(target_num)的显著性差异，并按医学研究论文摘要风格输出核心发现与高危风险特征清单。",
                "e.g., Create a clinical cardiology Skill that audits missingness, compares target_num across source_dataset and cp via ANOVA/Kruskal, and writes a structured medical risk report.",
            ),
            height=110,
            key="ai_skill_goal_input",
        )

        gen_c1, gen_c2 = st.columns([2, 3], vertical_alignment="center")
        with gen_c1:
            gen_clicked = st.button(
                tr(lang, "调用 AI 自动生成并保存 Skill", "Generate & Save Skill via AI"),
                type="primary",
                icon=":material/auto_awesome:",
                width="stretch",
            )
        with gen_c2:
            st.caption(
                tr(
                    lang,
                    "生成后将自动保存为 `skills/<skill_id>.md` 并自动挂载为当前分析 Skill。",
                    "Saved automatically to `skills/<skill_id>.md` and selected as your active Skill.",
                )
            )

        if gen_clicked:
            if not ai_goal.strip():
                st.warning(tr(lang, "请先输入你想创建的 Skill 需求描述。", "Please describe your Skill requirement first."))
            elif not llm_api_key.strip():
                st.warning(
                    tr(
                        lang,
                        "请先在左侧边栏【2. AI 接口与分析 Skill -> 配置 AI 模型接口】中填写 API Key（支持 DeepSeek / OpenAI / 通义等兼容接口）。",
                        "Please enter an API Key in Sidebar Section 2 (Configure AI API) first.",
                    ),
                    title=tr(lang, "未配置 API Key", "Missing API Key"),
                )
            else:
                with st.spinner(tr(lang, "正在调用 AI 设计并配置你的专属 Skill...", "Designing and saving your custom Skill via AI...")):
                    try:
                        new_sk = skill_mgr.generate_skill_with_ai(
                            user_goal=ai_goal,
                            api_key=llm_api_key,
                            base_url=llm_base_url,
                            model=llm_model,
                            dataset_columns=current_cols or None,
                            lang=lang,
                        )
                        st.session_state["pending_select_skill_id"] = new_sk.skill_id
                        st.session_state["last_created_skill_notice"] = (new_sk.skill_id, new_sk.name)
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(
                            tr(lang, f"AI 生成 Skill 失败：{exc}", f"Failed to generate Skill via AI: {exc}"),
                            title=tr(lang, "生成异常", "Generation Error"),
                        )

        if "last_created_skill_notice" in st.session_state:
            _cid, _cname = st.session_state["last_created_skill_notice"]
            st.success(
                tr(
                    lang,
                    f"专属 Skill「{_cname}」已生成并保存至 `skills/{_cid}.md`，且已自动挂载为当前分析 Skill！",
                    f"Skill '{_cname}' generated and saved to `skills/{_cid}.md`, and mounted as active Skill!",
                ),
                title=tr(lang, "Skill 配置完成", "Skill Created"),
                icon=":material/check_circle:",
            )
            st.button(
                tr(lang, "立即前往数据分析工作台，使用此 Skill 分析", "Go to Analytics Workbench & Use This Skill"),
                type="primary",
                icon=":material/rocket_launch:",
                on_click=_switch_to_analytics_with_skill,
                args=(_cid,),
                key="goto_analytics_after_gen_btn",
            )

    st.divider()
    st.subheader(
        tr(
            lang,
            ":material/edit_note: 第二步：管理、精调与分享本地 Skill 技能库 (`skills/*.md`)",
            ":material/edit_note: Step 2: Edit, Import & Share Local Skills (`skills/*.md`)",
        )
    )

    # Reload latest skills list
    all_skills = skill_mgr.list_skills()
    skills_by_id = {s.skill_id: s for s in all_skills}

    left_col, right_col = st.columns([1.3, 2.7])
    with left_col:
        edit_choices = ["__new__"] + [s.skill_id for s in all_skills]
        picked_edit_id = st.selectbox(
            tr(lang, "选择要查看/编辑的 Skill", "Select Skill to View / Edit"),
            options=edit_choices,
            format_func=lambda sid: (
                tr(lang, "+ 手动新建空白 Skill", "+ Create New Blank Skill")
                if sid == "__new__"
                else f"{skills_by_id[sid].name} ({sid})"
            ),
            key="skill_editor_pick",
        )

        st.markdown("---")
        imp_file = st.file_uploader(
            tr(lang, "导入外部 `.md` Skill 文件", "Import External `.md` Skill File"),
            type=["md"],
            key="import_skill_md_uploader",
        )
        if imp_file is not None:
            if st.button(tr(lang, "确认导入该 Skill", "Confirm Import"), icon=":material/upload:", width="stretch"):
                imported_sk = skill_mgr.import_skill_markdown(
                    imp_file.name,
                    imp_file.getvalue().decode("utf-8", errors="replace"),
                )
                st.success(tr(lang, f"已导入 Skill：{imported_sk.name}", f"Imported Skill: {imported_sk.name}"))
                st.rerun()

    with right_col:
        editing_sk = skills_by_id.get(picked_edit_id)
        e_id_default = editing_sk.skill_id if editing_sk else "my_custom_analyst"
        e_name_default = editing_sk.name if editing_sk else tr(lang, "我的专属行业分析师", "My Custom Domain Analyst")
        e_domain_default = editing_sk.domain if editing_sk else tr(lang, "自定义行业", "Custom Domain")
        e_desc_default = editing_sk.description if editing_sk else ""
        e_mhints_default = ", ".join(editing_sk.metric_hints) if editing_sk else ""
        e_dhints_default = ", ".join(editing_sk.dimension_hints) if editing_sk else ""
        e_body_default = (
            editing_sk.instructions
            if editing_sk
            else tr(
                lang,
                "## 角色定位\n你是一位资深数据分析师。\n\n## 必查分析清单\n1. 检查数据质量与缺失异常。\n2. 识别最显著的分群差异与核心驱动指标。\n\n## 输出报告模板\n- **核心结论**\n- **关键证据**\n- **可执行建议**",
                "## Role Persona\nYou are a Senior Data Analyst.\n\n## Mandatory Checklist\n1. Audit data quality & outliers.\n2. Identify statistically significant segments and key drivers.\n\n## Report Structure\n- **Executive Summary**\n- **Key Evidence**\n- **Actionable Recommendations**",
            )
        )

        with st.container(border=True):
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                in_id = st.text_input(
                    tr(lang, "Skill 唯一标识 (英文下划线)", "Skill ID (slug)"),
                    value=e_id_default,
                    key=f"ed_id_{picked_edit_id}",
                )
                in_domain = st.text_input(
                    tr(lang, "适用行业 / 领域", "Domain / Industry"),
                    value=e_domain_default,
                    key=f"ed_dom_{picked_edit_id}",
                )
            with f_c2:
                in_name = st.text_input(
                    tr(lang, "Skill 显示名称", "Skill Display Name"),
                    value=e_name_default,
                    key=f"ed_name_{picked_edit_id}",
                )
                in_desc = st.text_input(
                    tr(lang, "一句话能力简介", "Short Description"),
                    value=e_desc_default,
                    key=f"ed_desc_{picked_edit_id}",
                )

            h_c1, h_c2 = st.columns(2)
            with h_c1:
                in_mhints = st.text_input(
                    tr(lang, "优先关注的目标指标列名（逗号分隔，可选）", "Preferred Target Metric Hints (comma-separated)"),
                    value=e_mhints_default,
                    key=f"ed_mh_{picked_edit_id}",
                )
            with h_c2:
                in_dhints = st.text_input(
                    tr(lang, "优先关注的拆解维度列名（逗号分隔，可选）", "Preferred Dimension Hints (comma-separated)"),
                    value=e_dhints_default,
                    key=f"ed_dh_{picked_edit_id}",
                )

            in_body = st.text_area(
                tr(lang, "Skill 分析方法论、红线规则与报告模板 (Markdown)", "Skill Methodology, Red-Lines & Report Template (Markdown)"),
                value=e_body_default,
                height=240,
                key=f"ed_body_{picked_edit_id}",
            )

            b_c1, b_c2, b_c3, b_c4 = st.columns(4)
            with b_c1:
                if st.button(
                    tr(lang, "保存 Skill", "Save Skill"),
                    type="primary",
                    icon=":material/save:",
                    width="stretch",
                ):
                    saved_sk = AnalysisSkill(
                        skill_id=slugify_skill_id(in_id),
                        name=in_name.strip() or slugify_skill_id(in_id),
                        domain=in_domain.strip() or "General",
                        description=in_desc.strip(),
                        metric_hints=[x.strip() for x in in_mhints.split(",") if x.strip()],
                        dimension_hints=[x.strip() for x in in_dhints.split(",") if x.strip()],
                        instructions=in_body.strip(),
                    )
                    skill_mgr.save_skill(saved_sk)
                    st.session_state["pending_select_skill_id"] = saved_sk.skill_id
                    st.toast(tr(lang, f"已保存 `skills/{saved_sk.skill_id}.md`！", f"Saved `skills/{saved_sk.skill_id}.md`!"))
                    st.rerun()
            with b_c2:
                if editing_sk is not None:
                    st.button(
                        tr(lang, "用此 Skill 分析", "Use This Skill"),
                        icon=":material/rocket_launch:",
                        on_click=_switch_to_analytics_with_skill,
                        args=(editing_sk.skill_id,),
                        width="stretch",
                    )
            with b_c3:
                if editing_sk is not None:
                    st.download_button(
                        tr(lang, "导出 .md 分享", "Export .md"),
                        data=editing_sk.to_markdown().encode("utf-8"),
                        file_name=f"{editing_sk.skill_id}.md",
                        mime="text/markdown",
                        icon=":material/download:",
                        width="stretch",
                    )
            with b_c4:
                if editing_sk is not None:
                    if st.button(
                        tr(lang, "删除 Skill", "Delete Skill"),
                        icon=":material/delete:",
                        width="stretch",
                    ):
                        skill_mgr.delete_skill(editing_sk.skill_id)
                        if st.session_state.get("selected_skill_id") == editing_sk.skill_id:
                            st.session_state["pending_select_skill_id"] = "__none__"
                        st.rerun()

    st.stop()


# ======================================================================
# VIEW B: MAIN ANALYTICS WORKBENCH
# ======================================================================
st.caption(
    tr(
        lang,
        "原始数据规整合并 (.zip / .data / .names / CSV / Excel / Parquet) → 智能字段识别 → 挂载 Skill 一键分析与导出",
        "Raw Data Refinery (.zip / .data / .names / CSV / Excel / Parquet) → Smart Schema Mapping → Skill-Powered Analysis & Export",
    )
)

if not uploaded_files and not st.session_state.get("demo_loaded"):
    with st.container(border=True):
        st.subheader(
            tr(
                lang,
                ":material/upload_file: 请在左侧上传数据文件开始使用",
                ":material/upload_file: Upload your dataset on the left to begin",
            )
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                tr(
                    lang,
                    "**第一步：上传任意数据**\n\n支持直接上传规整好的 `.csv` / `.xlsx` / `.parquet`，也支持把 UCI 等公开数据集的 `.zip` 或整个文件夹里的 `.data`、`.names` 全选拖入。",
                    "**Step 1: Upload Any Dataset**\n\nDrop a clean `.csv` / `.xlsx` / `.parquet` file, or drag an entire UCI `.zip` archive or multi-file `.data` + `.names` folder.",
                )
            )
        with s2:
            st.markdown(
                tr(
                    lang,
                    "**第二步：一键规整与挂载 Skill**\n\n系统自动规整异构数据并识别字段；你还可以在顶部切换到【🧠 Skill 技能工坊】，用 AI 一键生成专属行业分析 Skill。",
                    "**Step 2: Refine Data & Mount a Skill**\n\nRaw archives are cleaned automatically. Open the **AI Skill Studio** above to build or select a custom domain Skill.",
                )
            )
        with s3:
            st.markdown(
                tr(
                    lang,
                    "**第三步：点击【开始一键分析】**\n\n底层确定性统计引擎精准计算，结合你的专属 Skill 输出深度报告，并一键导出 HTML、Word、Markdown 与明细 CSV。",
                    "**Step 3: One-Click Analysis & Export**\n\nRun deterministic statistics + your chosen Skill SOP and export offline HTML, Word (.docx), Markdown, and CSV packages.",
                )
            )
    st.stop()

# ----------------------------------------------------------------------
# Step 1: Inspect & Refine Uploaded Files
# ----------------------------------------------------------------------
if uploaded_files:
    file_tuples = tuple((f.name, f.getvalue()) for f in uploaded_files)
    upload_sig = "|".join(f"{f.name}:{f.size}" for f in uploaded_files)
else:
    _demo_csv = generate_demo_orders().to_csv(index=False).encode("utf-8-sig")
    file_tuples = (("demo_ecommerce_orders.csv", _demo_csv),)
    upload_sig = "demo_ecommerce_orders:builtin"
refinery_res = _cached_inspect_raw_files(file_tuples)

if not refinery_res.clusters:
    skipped_desc = "\n".join(f"- `{s.name}`: {s.reason}" for s in refinery_res.skipped_files[:15])
    st.error(
        tr(
            lang,
            f"在已上传的 {len(uploaded_files)} 个文件中未检出有效二维数据表。\n\n**扫描诊断明细：**\n{skipped_desc}\n\n提示：请确认包含有效数据文件（如 CSV / Excel，或 UCI 目录中的 `processed.*.data`），也可点击左侧【一键清空上传列表】后重新选择。",
            f"No valid 2D tabular data detected among the {len(uploaded_files)} uploaded files.\n\n**Diagnostic Log:**\n{skipped_desc}\n\nTip: Ensure valid tabular files (e.g., CSV, Excel, or `processed.*.data`) are included, or click 'Clear All Uploaded Files' in the sidebar.",
        ),
        title=tr(lang, "未检出可分析的数据表", "No Valid Data Table Detected"),
        icon=":material/report:",
    )
    st.stop()

is_analysis_running = st.session_state.get("active_analysis_sig") == upload_sig
is_refinery_collapsed = st.session_state.get("refinery_collapsed_sig") == upload_sig
show_refinery_open = refinery_res.needs_refinery_ui and (not is_refinery_collapsed)

if refinery_res.needs_refinery_ui:
    exp_title = tr(
        lang,
        "第一步：原始数据规整与合并工坊（可在下方微调分表/列名，或直接点【确认规整并开始分析】）",
        "Step 1: Raw Data Refinery & Merger (Review tables/headers or click 'Confirm & Run Analysis')",
    )
else:
    exp_title = tr(
        lang,
        "第一步：已加载标准数据表（点击可展开格式转换与缺失值高级清洗工具）",
        "Step 1: Clean Table Loaded (Expand for format conversion & missing-value rules)",
    )

with st.expander(exp_title, expanded=show_refinery_open, icon=":material/build:"):
    if refinery_res.skipped_files:
        skip_notes = "; ".join(f"`{s.name}` ({s.reason})" for s in refinery_res.skipped_files[:8])
        if len(refinery_res.skipped_files) > 8:
            skip_notes += tr(
                lang,
                f" 等共 {len(refinery_res.skipped_files)} 项",
                f" (+{len(refinery_res.skipped_files) - 8} more)",
            )
        st.info(
            tr(
                lang,
                f"已自动分拣并跳过非数据表文件：{skip_notes}",
                f"Automatically filtered non-tabular / metadata files: {skip_notes}",
            ),
            title=tr(lang, "智能文件分拣日志", "Smart File Triage Log"),
            icon=":material/filter_alt:",
        )

    if len(refinery_res.clusters) > 1:
        cluster_idx = st.selectbox(
            tr(
                lang,
                "检测到多组不同列数的表结构，请选择要分析的目标主表组",
                "Multiple table schemas detected — select target schema group",
            ),
            options=list(range(len(refinery_res.clusters))),
            format_func=lambda i: (
                f"{refinery_res.clusters[i].n_cols}-col group ({len(refinery_res.clusters[i].tables)} tables / {refinery_res.clusters[i].total_rows:,} rows)"
                if lang == "en"
                else refinery_res.clusters[i].label
            ),
            key=f"ref_cluster_{uploader_key}",
        )
    else:
        cluster_idx = 0

    active_cluster = refinery_res.clusters[cluster_idx]
    all_tbl_names = [t.name for t in active_cluster.tables]

    non_reproc_stems = {
        t.stem_label for t in active_cluster.tables if not t.name.lower().startswith("reprocessed.")
    }
    default_tbls = [
        t.name
        for t in active_cluster.tables
        if not (t.name.lower().startswith("reprocessed.") and t.stem_label in non_reproc_stems)
    ]

    cfg_c1, cfg_c2 = st.columns([3, 2])
    with cfg_c1:
        picked_tables = st.multiselect(
            tr(
                lang,
                f"选择要纳入分析的数据分表（当前结构 {active_cluster.n_cols} 列）",
                f"Select sub-tables to merge ({active_cluster.n_cols} columns)",
            ),
            options=all_tbl_names,
            default=default_tbls or all_tbl_names,
            key=f"ref_tbls_{uploader_key}_{cluster_idx}",
        )
    with cfg_c2:
        add_src_col = st.checkbox(
            tr(
                lang,
                "合并多表时自动新增 `source_dataset` 来源维度列",
                "Add `source_dataset` column when merging multiple tables",
            ),
            value=(len(default_tbls) > 1),
            key=f"ref_addsrc_{uploader_key}_{cluster_idx}",
        )
        default_neg9 = any(n.lower().startswith("reprocessed.") for n in (picked_tables or []))
        neg9_na = st.checkbox(
            tr(
                lang,
                "将 `-9 / -9.0 / -999` 视为缺失值编码",
                "Treat `-9 / -9.0 / -999` as missing values (NaN)",
            ),
            value=default_neg9,
            key=f"ref_neg9_{uploader_key}_{cluster_idx}",
        )

    hdr_c1, hdr_c2 = st.columns([2, 3])
    preset_codes = ["auto"]
    if active_cluster.n_cols == 14 and not any(t.has_original_header for t in active_cluster.tables):
        preset_codes.append("uci_heart_14")
    preset_codes.append("custom")

    def _fmt_hdr_mode(code: str) -> str:
        if code == "auto":
            return tr(lang, "自动识别表头", "Auto-Detected Headers")
        if code == "uci_heart_14":
            return tr(
                lang,
                "UCI Heart Disease 14列标准字段预设 (age, sex, cp...)",
                "UCI Heart Disease 14-Column Preset (age, sex, cp...)",
            )
        return tr(lang, "手动编辑列名", "Custom Comma-Separated Headers")

    with hdr_c1:
        hdr_mode = st.selectbox(
            tr(lang, "表头字段命名方式", "Column Naming Mode"),
            options=preset_codes,
            format_func=_fmt_hdr_mode,
            key=f"ref_hdrmode_{uploader_key}_{cluster_idx}",
        )

    if hdr_mode == "uci_heart_14":
        default_col_str = ", ".join(UCI_14_HEART_COLS)
    else:
        default_col_str = ", ".join(active_cluster.inferred_columns)

    with hdr_c2:
        col_input_str = st.text_input(
            tr(
                lang,
                f"目标表列名（共 {active_cluster.n_cols} 列，英文逗号分隔）",
                f"Target Column Names ({active_cluster.n_cols} columns, comma-separated)",
            ),
            value=default_col_str,
            key=f"ref_colstr_{uploader_key}_{cluster_idx}_{hdr_mode}",
        )

    parsed_custom_cols = [c.strip() for c in col_input_str.split(",") if c.strip()]
    if len(parsed_custom_cols) != active_cluster.n_cols:
        st.warning(
            tr(
                lang,
                f"输入的列名数 ({len(parsed_custom_cols)}) 与表格列数 ({active_cluster.n_cols}) 不一致，已暂用默认列名。",
                f"Entered {len(parsed_custom_cols)} column names, expected {active_cluster.n_cols}; falling back to auto headers.",
            ),
            icon=":material/info:",
        )
        parsed_custom_cols = list(active_cluster.inferred_columns)

    df = SmartDataRefinery.build_refined_dataframe(
        cluster=active_cluster,
        selected_table_names=picked_tables or all_tbl_names,
        custom_columns=parsed_custom_cols,
        add_source_column=add_src_col,
        treat_negative_nine_as_na=neg9_na,
    )
    st.session_state["last_dataset_columns"] = df.columns.tolist()

    if len(picked_tables) == 1:
        dataset_name = active_cluster.tables[0].stem_label
    else:
        dataset_name = f"merged_{active_cluster.tables[0].stem_label}_{len(picked_tables)}tables"

    st.dataframe(
        df.head(10),
        width="stretch",
        alt=tr(lang, "规整后的标准数据表前10行预览", "Preview of top 10 rows in the refined data table"),
    )

    act_c1, act_c2, act_c3, act_c4 = st.columns([2.4, 1.2, 1.2, 1.2])
    with act_c1:
        st.button(
            tr(lang, "确认规整表，立即开始一键分析", "Confirm Refined Table & Run Analysis"),
            type="primary",
            icon=":material/rocket_launch:",
            on_click=_activate_analysis_from_refinery,
            args=(upload_sig,),
            width="stretch",
            help=tr(
                lang,
                "无需先把 CSV 下载到本地再重传！点击直接对当前规整好的内存宽表启动全套分析",
                "Run full automated analysis directly on this in-memory refined table without re-uploading",
            ),
        )
    with act_c2:
        st.download_button(
            tr(lang, "另存为标准 CSV", "Save Clean CSV"),
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{dataset_name}_cleaned.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with act_c3:
        st.download_button(
            tr(lang, "另存为 Excel", "Save Clean Excel"),
            data=_to_excel_bytes(df),
            file_name=f"{dataset_name}_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/table_view:",
            width="stretch",
        )
    with act_c4:
        st.download_button(
            tr(lang, "另存为 Parquet", "Save Parquet"),
            data=_to_parquet_bytes(df),
            file_name=f"{dataset_name}_cleaned.parquet",
            mime="application/octet-stream",
            icon=":material/storage:",
            width="stretch",
        )


# ----------------------------------------------------------------------
# Drill-down filters: slice by dimension values / date range, then the
# whole pipeline below re-runs on the subset.
# ----------------------------------------------------------------------
_pre_schema = SmartSchemaMapper.infer(df)
_drill_dims = [d for d in _pre_schema.dimensions if df[d].nunique(dropna=True) <= 30][:3]
with st.expander(
    tr(lang, "🔍 下钻筛选（按维度/日期切片后重新分析）", "🔍 Drill-down Filters (slice, then re-analyze)"),
    expanded=False,
):
    _value_filters: dict[str, list] = {}
    if _drill_dims:
        _cols = st.columns(len(_drill_dims))
        for _i, _dim in enumerate(_drill_dims):
            with _cols[_i]:
                _options = sorted(df[_dim].dropna().unique().tolist(), key=str)
                _value_filters[_dim] = st.multiselect(
                    tr(lang, f"筛选 {_dim}（空选=全部）", f"Filter {_dim} (empty = all)"),
                    options=_options,
                    default=[],
                    key=f"drill_{dataset_name}_{_dim}",
                )
    _date_start = _date_end = None
    if _pre_schema.timestamp:
        _parsed = pd.to_datetime(df[_pre_schema.timestamp], errors="coerce").dropna()
        if not _parsed.empty:
            _d1, _d2 = st.columns(2)
            with _d1:
                _date_start = st.date_input(
                    tr(lang, "开始日期", "Start Date"),
                    value=_parsed.min().date(),
                    key=f"drill_{dataset_name}_start",
                )
            with _d2:
                _date_end = st.date_input(
                    tr(lang, "结束日期", "End Date"),
                    value=_parsed.max().date(),
                    key=f"drill_{dataset_name}_end",
                )
    _filtered = apply_drilldown_filters(
        df, _value_filters, _pre_schema.timestamp, _date_start, _date_end
    )
    if len(_filtered) == 0:
        st.warning(tr(lang, "筛选后没有数据，请放宽条件。", "No rows match the filters; please widen them."))
        st.stop()
    if len(_filtered) < len(df):
        st.caption(
            tr(
                lang,
                f"下钻筛选生效：{len(df):,} 行 → {len(_filtered):,} 行，下方分析基于筛选后数据。",
                f"Drill-down active: {len(df):,} → {len(_filtered):,} rows; analysis below uses the subset.",
            )
        )
        df = _filtered

# ----------------------------------------------------------------------
# Step 2: Confirm Semantic Field Mapping (Enhanced with Active Skill Hints)
# ----------------------------------------------------------------------
auto_schema = SmartSchemaMapper.infer(df)
all_cols = df.columns.tolist()

# Apply active Skill metric/dimension hints as smart defaults when columns match
default_metric = auto_schema.metric
default_dims = [d for d in auto_schema.dimensions if d in all_cols]
if active_skill is not None:
    cols_lower = {c.lower(): c for c in all_cols}
    for mh in active_skill.metric_hints:
        if mh.lower() in cols_lower:
            default_metric = cols_lower[mh.lower()]
            break
    matched_dims = [cols_lower[dh.lower()] for dh in active_skill.dimension_hints if dh.lower() in cols_lower]
    if matched_dims:
        default_dims = list(dict.fromkeys(matched_dims + default_dims))[:6]

key_prefix = f"schema_{dataset_name}_{len(all_cols)}_{selected_skill_id}"

with st.container(border=True):
    st.subheader(
        tr(
            lang,
            ":material/tune: 第二步：确认分析字段映射并启动分析",
            ":material/tune: Step 2: Confirm Field Mapping & Launch Analysis",
        )
    )
    skill_badge = (
        tr(lang, f" | 当前挂载 Skill：`{active_skill.name}`", f" | Active Skill: `{active_skill.name}`")
        if active_skill is not None
        else ""
    )
    st.caption(
        tr(
            lang,
            f"当前就绪数据表：`{dataset_name}`（共 **{len(df):,} 行 × {df.shape[1]} 列**）{skill_badge}。系统已自动推断核心分析字段：",
            f"Ready dataset: `{dataset_name}` (**{len(df):,} rows × {df.shape[1]} columns**){skill_badge}. Core fields auto-detected below:",
        )
    )

    m_c1, m_c2, m_c3 = st.columns([1.5, 2.2, 1.3])
    with m_c1:
        m_col = _opt_select(
            tr(lang, "核心评估指标 / 目标列 (metric)", "Target Metric / Value Column"),
            all_cols,
            default_metric,
            f"{key_prefix}_metric",
            lang,
        )
    with m_c2:
        dims_selected = st.multiselect(
            tr(
                lang,
                "多维分群 / 异动拆解维度 (如地区、渠道、性别、来源表等)",
                "Breakdown Dimensions (e.g., region, channel, segment, source)",
            ),
            options=all_cols,
            default=default_dims,
            key=f"{key_prefix}_dims",
        )
    with m_c3:
        t_col = _opt_select(
            tr(lang, "时间字段 (可选，用于趋势/留存)", "Timestamp Column (Optional)"),
            all_cols,
            auto_schema.timestamp,
            f"{key_prefix}_ts",
            lang,
        )

    with st.expander(
        tr(
            lang,
            "展开更多高级业务角色字段（用户ID / 商品列 / 转化漏斗事件列 / A-B实验分组列）",
            "Advanced Business Role Mappings (User ID / Item / Funnel Event / A-B Variant)",
        ),
        expanded=False,
    ):
        adv_c1, adv_c2, adv_c3 = st.columns(3)
        with adv_c1:
            u_col = _opt_select(
                tr(lang, "用户标识 (user_id, 用于RFM/留存/漏斗)", "User ID (RFM / Cohort / Funnel)"),
                all_cols,
                auto_schema.user_id,
                f"{key_prefix}_uid",
                lang,
            )
            o_col = _opt_select(
                tr(lang, "订单号 (order_id, 可选)", "Order ID (Optional)"),
                all_cols,
                auto_schema.order_id,
                f"{key_prefix}_oid",
                lang,
            )
        with adv_c2:
            i_col = _opt_select(
                tr(lang, "商品/标的列 (用于帕累托二八分析)", "Item / Product Column (Pareto ABC)"),
                all_cols,
                auto_schema.item_id,
                f"{key_prefix}_item",
                lang,
            )
            e_col = _opt_select(
                tr(lang, "行为事件列 (用于全链路转化漏斗)", "Funnel Event Column"),
                all_cols,
                auto_schema.event_col,
                f"{key_prefix}_ev",
                lang,
            )
        with adv_c3:
            g_col = _opt_select(
                tr(lang, "A/B实验分组列 (control/treatment)", "A/B Experiment Group Column"),
                all_cols,
                auto_schema.group_col,
                f"{key_prefix}_grp",
                lang,
            )
            c_col = _opt_select(
                tr(lang, "二元转化标记列 (0/1)", "Binary Conversion Column (0/1)"),
                all_cols,
                auto_schema.conversion_col,
                f"{key_prefix}_conv",
                lang,
            )

    funnel_stages = order_funnel_stages(df, e_col, u_col) if e_col else []
    active_schema = SchemaMapping(
        user_id=u_col,
        timestamp=t_col,
        metric=m_col,
        quantity=auto_schema.quantity,
        order_id=o_col,
        item_id=i_col,
        dimensions=dims_selected,
        event_col=e_col,
        funnel_stages=funnel_stages,
        group_col=g_col,
        conversion_col=c_col,
        confidence_notes=auto_schema.confidence_notes,
    )

    if not is_analysis_running:
        st.button(
            tr(lang, "开始一键数据分析", "Run One-Click Analysis"),
            type="primary",
            icon=":material/rocket_launch:",
            on_click=_activate_analysis,
            args=(upload_sig,),
            width="stretch",
        )
        st.stop()
    else:
        btn_col1, btn_col2 = st.columns([4, 1], vertical_alignment="center")
        with btn_col1:
            st.success(
                tr(
                    lang,
                    "已完成一键分析！修改上方任意字段映射、切换挂载 Skill 或点击右上角切换中/英文后，下方看板与报告将实时联动更新。",
                    "Analysis active! Adjusting mappings, switching Skills, or toggling language updates charts and reports live.",
                ),
                icon=":material/check_circle:",
            )
        with btn_col2:
            if refinery_res.needs_refinery_ui and is_refinery_collapsed:
                st.button(
                    tr(lang, "展开第一步规整设置", "Edit Step 1 Refinery"),
                    icon=":material/edit:",
                    on_click=_reopen_refinery,
                    width="stretch",
                )

# ----------------------------------------------------------------------
# Step 3: Execute Analysis & Render Interactive Results + Skill AI Report
# ----------------------------------------------------------------------
report = run_one_click_analysis(
    df,
    dataset_name=dataset_name,
    schema=active_schema,
    lang=lang,
)

llm_state_key = f"llm_narrative_{upload_sig}_{lang}_{selected_skill_id}"
llm_auto_attempted_key = f"llm_auto_tried_{upload_sig}_{lang}_{selected_skill_id}"
llm_err_key = f"llm_err_{upload_sig}_{lang}_{selected_skill_id}"

# Auto-run AI + Active Skill immediately when API Key is configured so AI is truly part of One-Click Analysis!
if llm_api_key.strip() and (llm_state_key not in st.session_state) and (llm_auto_attempted_key not in st.session_state):
    st.session_state[llm_auto_attempted_key] = True
    st.session_state.pop(llm_err_key, None)
    auto_spinner = (
        tr(
            lang,
            f"正在自动调用 AI 并挂载 Skill「{active_skill.name}」进行深度诊断...",
            f"Auto-running AI analysis with Skill '{active_skill.name}'...",
        )
        if active_skill is not None
        else tr(
            lang,
            "正在自动调用 AI 分析师生成深度解读报告...",
            "Auto-running AI Analyst diagnostic report...",
        )
    )
    with st.spinner(auto_spinner):
        try:
            auto_narrative = generate_llm_advisor_narrative(
                report=report,
                api_key=llm_api_key,
                base_url=llm_base_url,
                model=llm_model,
                business_context=llm_ctx,
                skill=active_skill,
            )
            st.session_state[llm_state_key] = auto_narrative
        except Exception as exc:  # noqa: BLE001
            st.session_state[llm_err_key] = str(exc)

if llm_state_key in st.session_state:
    report.llm_narrative = st.session_state[llm_state_key]
    if active_skill is not None:
        report.active_skill_name = active_skill.name

st.subheader(
    tr(
        lang,
        ":material/assessment: 第三步：一键分析诊断结果与报告导出",
        ":material/assessment: Step 3: Diagnostic Results & Deliverable Exports",
    )
)

top_c1, top_c2, top_c3, top_c4 = st.columns(4)
top_c1.metric(
    tr(lang, "分析数据规模", "Dataset Shape"),
    tr(lang, f"{report.row_count:,} 行 × {report.col_count} 列", f"{report.row_count:,} × {report.col_count}"),
)
top_c2.metric(
    tr(lang, "激活分析引擎", "Active Engines"),
    tr(lang, f"{len(report.sections)} 个模块", f"{len(report.sections)} Modules"),
)
top_c3.metric(
    tr(lang, "提炼关键洞察", "Key Insights"),
    tr(lang, f"{len(report.all_insights)} 条结论", f"{len(report.all_insights)} Findings"),
)
top_c4.metric(
    tr(lang, "可导出明细清单", "Actionable CSVs"),
    tr(lang, f"{len(report.actionable_exports)} 份 CSV", f"{len(report.actionable_exports)} Lists"),
)

ai_btn_label = (
    tr(lang, f"用 Skill 执行 AI 深度分析", f"Run AI Analysis with Skill")
    if active_skill is not None
    else tr(lang, "生成 AI 顾问报告", "Generate AI Report")
)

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
with dl_c5:
    if st.button(ai_btn_label, icon=":material/psychology:", width="stretch"):
        if not llm_api_key.strip():
            st.warning(
                tr(
                    lang,
                    "请先在左侧边栏【2. AI 接口与分析 Skill -> 配置 AI 模型接口】中填写 API Key。",
                    "Please enter an API Key in Sidebar Section 2 (Configure AI API) first.",
                ),
                title=tr(lang, "未配置 API Key", "Missing API Key"),
            )
        else:
            spinner_txt = (
                tr(
                    lang,
                    f"正在挂载 Skill「{active_skill.name}」并基于精准统计摘要生成深度报告...",
                    f"Running Skill '{active_skill.name}' on verified statistical summary...",
                )
                if active_skill is not None
                else tr(
                    lang,
                    "正在基于确定性统计摘要撰写策略报告...",
                    "Drafting executive strategy memo from verified statistics...",
                )
            )
            with st.spinner(spinner_txt):
                try:
                    narrative = generate_llm_advisor_narrative(
                        report=report,
                        api_key=llm_api_key,
                        base_url=llm_base_url,
                        model=llm_model,
                        business_context=llm_ctx,
                        skill=active_skill,
                    )
                    st.session_state[llm_state_key] = narrative
                    report.llm_narrative = narrative
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        tr(lang, f"调用大模型接口失败：{exc}", f"LLM API call failed: {exc}"),
                        title=tr(lang, "请求异常", "API Error"),
                    )

st.divider()

sec_list = list(report.sections.values())
tab_titles = (
    [
        tr(lang, "诊断总览 & AI 深度报告", "Executive Overview & AI Report"),
        tr(lang, "💬 AI 智能追问 (自动写代码画图)", "💬 AI Data Analyst (Live Code & Charts)"),
    ]
    + [sec.title for sec in sec_list]
    + [tr(lang, "数据预览与字段识别日志", "Data Preview & Schema Log")]
)
tabs = st.tabs(tab_titles)

with tabs[0]:
    if report.llm_narrative:
        memo_heading = (
            tr(lang, f"🧠 Skill 深度诊断报告：{report.active_skill_name}", f"🧠 Skill-Powered Report: {report.active_skill_name}")
            if report.active_skill_name
            else tr(lang, "🤖 AI 首席商业顾问诊断备忘录", "🤖 AI Chief Business Advisor Memo")
        )
        st.subheader(memo_heading)
        st.info(
            report.llm_narrative,
            title=tr(lang, "基于确定性统计结果自动生成（零算数幻觉）", "Grounded on Verified Statistics (Zero Hallucination)"),
            icon=":material/psychology:",
        )
        st.divider()
    elif llm_err_key in st.session_state:
        st.warning(
            tr(
                lang,
                f"自动调用 AI 深度诊断时返回错误：`{st.session_state[llm_err_key]}`。请检查左侧 API Base URL、模型名称与 Key 余额，修复后点击上方【用 Skill 执行 AI 深度分析】按钮重试。",
                f"Auto AI diagnosis returned an error: `{st.session_state[llm_err_key]}`. Check API Base URL, model name, and key quota in the sidebar, then click 'Run AI Analysis' above.",
            ),
            title=tr(lang, "AI 深度诊断调用失败", "AI Diagnosis Error"),
            icon=":material/warning:",
        )
    elif not llm_api_key.strip():
        st.info(
            tr(
                lang,
                "在左侧边栏【2. AI 接口与分析 Skill -> 配置 AI 模型接口】中填入并保存 API Key 后，点击一键分析将**自动生成 AI + Skill 深度报告**，并解锁【💬 AI 智能追问（自动写代码画图）】功能。",
                "Save an API Key in Sidebar Section 2 (Configure AI API) to auto-generate AI + Skill reports on every run and unlock live code-executing AI Q&A.",
            ),
            title=tr(lang, "尚未配置 AI API Key（当前为纯离线确定性统计模式）", "Offline Deterministic Mode (No API Key Configured)"),
            icon=":material/key:",
        )

    st.subheader(tr(lang, "核心数据发现与行动建议", "Core Findings & Action Recommendations"))
    for ic in report.all_insights:
        _render_insight_card(ic, lang=lang)

    if report.actionable_exports:
        st.subheader(tr(lang, "可直接落地的业务人群包 / 异常明细导出", "Actionable Target Lists & Anomaly Exports"))
        st.caption(
            tr(
                lang,
                "已采用 UTF-8-SIG 编码，下载后直接用 Excel 打开零乱码：",
                "Encoded in UTF-8-SIG BOM for clean Excel compatibility:",
            )
        )
        for exp_name, exp_df in report.actionable_exports.items():
            row_lbl = tr(lang, f"共 {len(exp_df):,} 条记录", f"{len(exp_df):,} rows")
            with st.expander(f"{exp_name}.csv ({row_lbl})", expanded=True):
                st.download_button(
                    tr(lang, f"下载 {exp_name}.csv", f"Download {exp_name}.csv"),
                    data=exp_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{exp_name}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key=f"dl_csv_{exp_name}_{lang}",
                )
                st.dataframe(
                    exp_df.head(20),
                    width="stretch",
                    alt=tr(lang, f"{exp_name} 明细清单前20行预览", f"Top 20 rows preview of {exp_name}"),
                )
    else:
        st.markdown(build_offline_executive_summary(report))

# Tab 1: Interactive AI Code-Executing Data Analyst
with tabs[1]:
    st.subheader(
        tr(
            lang,
            ":material/terminal: AI 智能数据分析师（自动编写并执行 Python/Pandas/Plotly 代码）",
            ":material/terminal: Interactive AI Data Analyst (Live Python/Pandas/Plotly Execution)",
        )
    )
    if active_skill is not None:
        st.caption(
            tr(
                lang,
                f"当前已挂载专属 Skill：**{active_skill.name}**（AI 写代码与解读结论时将严格遵循该 Skill 的领域规范）。",
                f"Active Skill: **{active_skill.name}** (AI code & interpretation follow this Skill's SOP).",
            )
        )
    else:
        st.caption(
            tr(
                lang,
                "用自然语言向当前数据表提问，AI 会实时编写并运行 Pandas + Plotly 代码算出真实数字、绘制交互图表并给出专业解读。",
                "Ask any question in natural language — AI writes and runs real Pandas + Plotly code on your DataFrame and interprets the verified results.",
            )
        )

    chat_key = f"ai_chat_history_{upload_sig}"
    st.session_state.setdefault(chat_key, [])

    # Smart starter question buttons tailored to current dataset columns
    target_hint = m_col or all_cols[-1]
    dim_hint = dims_selected[0] if dims_selected else all_cols[0]
    starter_qs = [
        tr(
            lang,
            f"按 `{dim_hint}` 分组统计 `{target_hint}` 的均值、中位数和样本量，并画一张交互柱状图给出核心结论",
            f"Compare mean, median, and count of `{target_hint}` across `{dim_hint}` with an interactive bar chart",
        ),
        tr(
            lang,
            f"分析各字段的缺失率分布并按 `{dim_hint}` 对比缺失情况，给出数据清洗建议",
            f"Analyze missing value distribution across columns and compare by `{dim_hint}`",
        ),
        tr(
            lang,
            f"找出 `{target_hint}` 最高的 Top 15 条样本记录，总结它们的共同特征",
            f"Find the top 15 records with the highest `{target_hint}` and summarize their shared traits",
        ),
    ]

    picked_starter: str | None = None
    q_cols = st.columns(3)
    for q_idx, q_text in enumerate(starter_qs):
        with q_cols[q_idx]:
            if st.button(q_text, key=f"starter_q_{upload_sig}_{q_idx}", width="stretch"):
                picked_starter = q_text

    with st.form(key=f"ai_ask_form_{upload_sig}", clear_on_submit=True):
        custom_q = st.text_input(
            tr(lang, "输入你想追问的数据分析问题", "Ask a custom data analysis question"),
            placeholder=tr(
                lang,
                f"例如：对比不同 `{dim_hint}` 下 `{target_hint}` 的分布差异，或者按年龄段统计风险占比并画图...",
                f"e.g., Compare `{target_hint}` distribution across `{dim_hint}` with a boxplot...",
            ),
        )
        ask_submitted = st.form_submit_button(
            tr(lang, "让 AI 写代码分析并画图", "Run AI Code Analysis"),
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    pending_question = picked_starter or (custom_q.strip() if ask_submitted and custom_q.strip() else None)
    if pending_question:
        if not llm_api_key.strip():
            st.warning(
                tr(
                    lang,
                    "请先在左侧边栏【配置 AI 模型接口】填入 API Key 并保存到本地。",
                    "Please enter and save your API Key in Sidebar Section 2 first.",
                ),
                title=tr(lang, "需要 API Key", "API Key Required"),
            )
        else:
            with st.spinner(
                tr(
                    lang,
                    "AI 正在编写并安全执行 Python/Plotly 分析代码...",
                    "AI is writing and executing live Python/Plotly analysis code...",
                )
            ):
                try:
                    turn = ask_ai_data_analyst(
                        df=df,
                        question=pending_question,
                        api_key=llm_api_key,
                        base_url=llm_base_url,
                        model=llm_model,
                        skill=active_skill,
                        lang=lang,
                    )
                    st.session_state[chat_key].insert(0, turn)
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        tr(lang, f"AI 分析执行异常：{exc}", f"AI analysis error: {exc}"),
                        title=tr(lang, "执行失败", "Execution Error"),
                    )

    history: list[AIAnalysisTurn] = st.session_state.get(chat_key, [])
    if history:
        for h_i, turn in enumerate(history):
            with st.container(border=True):
                st.markdown(f"**🙋 {tr(lang, '提问', 'Question')}**：{turn.question}")
                st.markdown(turn.answer)
                if turn.result_fig is not None:
                    st.plotly_chart(
                        turn.result_fig,
                        width="stretch",
                        key=f"ai_turn_fig_{upload_sig}_{h_i}_{lang}",
                        alt=f"AI generated chart for: {turn.question}",
                    )
                if turn.result_df is not None and not turn.result_df.empty:
                    st.dataframe(
                        turn.result_df.head(50),
                        width="stretch",
                        alt=f"AI computed summary table for: {turn.question}",
                    )
                if turn.code:
                    with st.expander(tr(lang, "查看 AI 实际执行的 Python 代码", "Inspect Executed Python Code"), expanded=False):
                        st.code(turn.code, language="python")

for idx, sec in enumerate(sec_list, start=2):
    with tabs[idx]:
        st.caption(sec.description)
        if sec.summary_kpis:
            kpi_cols = st.columns(len(sec.summary_kpis))
            for k_col, (k_label, k_val) in zip(kpi_cols, sec.summary_kpis.items()):
                k_col.metric(k_label, str(k_val))

        for ic in sec.insights:
            _render_insight_card(ic, lang=lang)

        for fig_key, fig in sec.figures.items():
            fig_title = str(fig.layout.title.text or sec.title)
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"plot_{dataset_name}_{sec.key}_{fig_key}_{lang}",
                alt=f"{sec.title}: {fig_title}",
            )

        for tbl_name, tbl_df in sec.tables.items():
            st.markdown(f"**{tbl_name}**")
            st.dataframe(
                tbl_df,
                width="stretch",
                alt=tr(lang, f"{sec.title}中的{tbl_name}汇总明细", f"{tbl_name} summary table in {sec.title}"),
            )

with tabs[-1]:
    st.subheader(tr(lang, "智能字段语义识别日志", "Smart Schema Detection Log"))
    notes_df = pd.DataFrame(
        [
            {
                tr(lang, "角色槽位", "Semantic Role"): k,
                tr(lang, "识别说明", "Detection Note"): v,
            }
            for k, v in active_schema.confidence_notes.items()
        ]
    )
    if not notes_df.empty:
        st.table(
            notes_df,
            width="stretch",
            alt=tr(lang, "自动识别的各字段角色映射说明列表", "Auto-detected column semantic role notes"),
        )
    st.subheader(tr(lang, "当前分析宽表前 100 行预览", "Dataset Preview (Top 100 Rows)"))
    st.dataframe(
        df.head(100),
        width="stretch",
        alt=tr(lang, f"{dataset_name} 分析宽表前100行样本数据", f"First 100 sample rows of {dataset_name}"),
    )
