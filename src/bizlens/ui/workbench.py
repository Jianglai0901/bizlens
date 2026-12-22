"""Analytics workbench: refinery, drill-down, field mapping (split from app.py)."""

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


def render_workbench(lang, uploaded_files, active_skill, uploader_key, selected_skill_id):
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

    return {
        "df": df,
        "dataset_name": dataset_name,
        "active_schema": active_schema,
        "upload_sig": upload_sig,
        "m_col": m_col,
        "all_cols": all_cols,
        "dims_selected": dims_selected,
    }
