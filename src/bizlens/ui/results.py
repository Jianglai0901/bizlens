"""Analysis results, exports and AI analyst tabs (split from app.py)."""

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

from bizlens.ui.export import render_export_downloads

def render_results(lang, ctx, active_skill, selected_skill_id, llm_base_url, llm_model, llm_api_key, llm_ctx):
    df = ctx["df"]
    dataset_name = ctx["dataset_name"]
    active_schema = ctx["active_schema"]
    upload_sig = ctx["upload_sig"]
    m_col = ctx["m_col"]
    all_cols = ctx["all_cols"]
    dims_selected = ctx["dims_selected"]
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

    dl_c5 = render_export_downloads(lang, report, dataset_name)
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
