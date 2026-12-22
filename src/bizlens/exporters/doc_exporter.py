"""Markdown and Microsoft Word (.docx) Business Review Document Exporters (Bilingual zh/en)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Union
import pandas as pd
from docx import Document

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisReport
from bizlens.core.refinery import sanitize_xml_text
from bizlens.insights.llm_advisor import build_offline_executive_summary


def _df_to_markdown_grid(df: pd.DataFrame, max_rows: int = 15) -> str:
    """Convert DataFrame to standard GitHub-Flavored Markdown table."""
    sub = df.head(max_rows).astype(object).where(lambda d: d.notna(), "-")
    cols = [str(c) for c in sub.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body_lines = []
    for _, row in sub.iterrows():
        cells = [str(v).replace("|", "\\|").replace("\n", " ") for v in row.tolist()]
        body_lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + body_lines)


def render_markdown_report(report: AnalysisReport) -> str:
    """Render full structured Markdown business analysis review document in report.lang."""
    lang = report.lang
    lines: list[str] = [
        tr(
            lang,
            f"# 🔭 BizLens 商业数据分析复盘报告：{report.dataset_name}",
            f"# 🔭 BizLens Business Analytics Review: {report.dataset_name}",
        ),
        "",
        f"- **{tr(lang, '生成时间', 'Generated At')}**: {report.generated_at}",
        tr(
            lang,
            f"- **数据规模**：{report.row_count:,} 行 × {report.col_count} 列",
            f"- **Dataset Shape**: {report.row_count:,} rows × {report.col_count} columns",
        ),
        f"- **{tr(lang, '激活分析模块', 'Active Modules')}**: {len(report.sections)}",
        "",
        "---",
        "",
        tr(lang, "## 一、 核心商业诊断总览（Executive Summary）", "## 1. Executive Summary"),
        "",
        build_offline_executive_summary(report),
        "",
    ]

    if report.llm_narrative:
        lines.extend(
            [
                "---",
                "",
                tr(lang, "## 二、 AI 首席商业顾问深度策略报告", "## 2. AI Chief Business Advisor Strategy Memo"),
                "",
                report.llm_narrative,
                "",
            ]
        )

    sec_heading = (
        tr(lang, "## 三、 分模块详细数据拆解与落地建议", "## 3. Detailed Module Breakdown & Action Plan")
        if report.llm_narrative
        else tr(lang, "## 二、 分模块详细数据拆解与落地建议", "## 2. Detailed Module Breakdown & Action Plan")
    )
    lines.extend(["---", "", sec_heading, ""])

    for idx, sec in enumerate(report.sections.values(), start=1):
        lines.append(f"### {idx}. {sec.title}")
        if sec.description:
            lines.append(f"> {sec.description}")
        lines.append("")

        if sec.summary_kpis:
            kpi_str = " | ".join(f"**{k}**: `{v}`" for k, v in sec.summary_kpis.items())
            lines.append(f"- {tr(lang, '核心指标快照', 'Key Metrics Snapshot')}: {kpi_str}")
            lines.append("")

        for ic in sec.insights:
            lines.extend(
                [
                    f"#### 💡 {ic.title}",
                    f"- **📊 {tr(lang, '核心表现', 'Key Finding')}**: {ic.finding}",
                    f"- **🔍 {tr(lang, '归因诊断', 'Root Cause')}**: {ic.root_cause}",
                    f"- **🎯 {tr(lang, '落地动作', 'Recommended Action')}**: {ic.action}",
                    "",
                ]
            )

        for t_name, t_df in sec.tables.items():
            lines.append(f"**📋 {t_name} (Top {min(15, len(t_df))})**")
            lines.append("")
            lines.append(_df_to_markdown_grid(t_df, max_rows=15))
            lines.append("")

    return "\n".join(lines)


def save_markdown_report(report: AnalysisReport, path: Union[str, Path]) -> Path:
    """Write Markdown review report to file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown_report(report), encoding="utf-8")
    return out


def render_docx_bytes(report: AnalysisReport) -> bytes:
    """Build a formatted Microsoft Word (.docx) business review report in report.lang."""
    lang = report.lang
    doc = Document()
    doc.add_heading(
        tr(
            lang,
            f"BizLens 商业数据分析复盘报告：{report.dataset_name}",
            f"BizLens Business Analytics Review: {report.dataset_name}",
        ),
        level=0,
    )

    meta_p = doc.add_paragraph()
    meta_p.add_run(f"{tr(lang, '生成时间', 'Generated')}: {report.generated_at}    |    ")
    meta_p.add_run(
        tr(
            lang,
            f"数据规模：{report.row_count:,} 行 × {report.col_count} 列    |    ",
            f"Shape: {report.row_count:,} rows × {report.col_count} cols    |    ",
        )
    )
    meta_p.add_run(f"{tr(lang, '分析模块', 'Modules')}: {len(report.sections)}")

    doc.add_heading(tr(lang, "一、 核心商业洞察与行动清单", "1. Core Insights & Action Plan"), level=1)
    for ic in report.all_insights:
        p = doc.add_paragraph(style="List Number")
        r_title = p.add_run(f"[{ic.module}] {ic.title}\n")
        r_title.bold = True
        p.add_run(f"• {tr(lang, '核心表现', 'Key Finding')}: {ic.finding}\n")
        p.add_run(f"• {tr(lang, '归因诊断', 'Root Cause')}: {ic.root_cause}\n")
        p.add_run(f"• {tr(lang, '落地动作', 'Recommended Action')}: {ic.action}")

    if report.llm_narrative:
        doc.add_heading(tr(lang, "二、 AI 首席商业顾问策略备忘录", "2. AI Chief Business Advisor Memo"), level=1)
        for para in report.llm_narrative.split("\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

    doc.add_heading(tr(lang, "分模块关键指标与明细表", "Detailed Module Metrics & Tables"), level=1)
    for sec in report.sections.values():
        doc.add_heading(sec.title, level=2)
        if sec.summary_kpis:
            kpi_text = "  |  ".join(f"{k}: {v}" for k, v in sec.summary_kpis.items())
            doc.add_paragraph(kpi_text)

        for t_name, t_df in sec.tables.items():
            doc.add_heading(t_name, level=3)
            preview = t_df.head(12).astype(object).where(lambda d: d.notna(), "-")
            tbl = doc.add_table(rows=1, cols=len(preview.columns))
            tbl.style = "Table Grid"
            hdr_cells = tbl.rows[0].cells
            for c_i, col_name in enumerate(preview.columns):
                hdr_cells[c_i].text = sanitize_xml_text(col_name)
            for _, row in preview.iterrows():
                row_cells = tbl.add_row().cells
                for c_i, val in enumerate(row.tolist()):
                    row_cells[c_i].text = sanitize_xml_text(val)

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def save_docx_report(report: AnalysisReport, path: Union[str, Path]) -> Path:
    """Save Word (.docx) review report to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render_docx_bytes(report))
    return out
