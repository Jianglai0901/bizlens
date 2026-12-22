"""Skill Studio view (split from app.py, logic unchanged)."""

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


def render_skill_studio(lang, skill_mgr, all_skills):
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


