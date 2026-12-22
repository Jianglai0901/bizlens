"""Deterministic Executive Summary & Skill-Powered Grounded LLM Business Advisor (Bilingual zh/en)."""

from __future__ import annotations

import json
from typing import Any, Optional

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisReport
from bizlens.skills.manager import AnalysisSkill


def build_verified_stats_payload(report: AnalysisReport) -> dict[str, Any]:
    """Serialize verified deterministic metrics & insights into a hallucination-free JSON summary."""
    sections_payload: dict[str, Any] = {}
    for key, sec in report.sections.items():
        table_previews: dict[str, list[dict[str, Any]]] = {}
        for t_name, t_df in sec.tables.items():
            table_previews[t_name] = t_df.head(8).to_dict(orient="records")
        sections_payload[key] = {
            "title": sec.title,
            "kpis": sec.summary_kpis,
            "insights": [
                {
                    "title": ic.title,
                    "severity": ic.severity,
                    "finding": ic.finding,
                    "root_cause": ic.root_cause,
                    "action": ic.action,
                }
                for ic in sec.insights
            ],
            "top_table_rows": table_previews,
        }

    return {
        "dataset_name": report.dataset_name,
        "generated_at": report.generated_at,
        "language": report.lang,
        "shape": {"rows": report.row_count, "columns": report.col_count},
        "detected_schema": {
            "user_id": report.schema.user_id,
            "timestamp": report.schema.timestamp,
            "metric": report.schema.metric,
            "item_id": report.schema.item_id,
            "dimensions": report.schema.dimensions,
            "event_col": report.schema.event_col,
            "group_col": report.schema.group_col,
            "conversion_col": report.schema.conversion_col,
        },
        "sections": sections_payload,
        "actionable_csv_deliverables": {
            name: len(df) for name, df in report.actionable_exports.items()
        },
    }


def build_offline_executive_summary(report: AnalysisReport) -> str:
    """Generate a cohesive executive summary in Chinese or English without any external LLM API."""
    lang = report.lang
    intro = tr(
        lang,
        f"本报告由 **BizLens 确定性商业分析引擎** 自动生成，针对数据集 `{report.dataset_name}`（共 **{report.row_count:,}** 行 × **{report.col_count}** 列）完成了自动化字段语义映射与多模型交叉诊断，共点亮 **{len(report.sections)}** 个核心分析模块、提炼出 **{len(report.all_insights)}** 条结构化洞察：",
        f"Generated automatically by the **BizLens Deterministic Analytics Engine** for dataset `{report.dataset_name}` (**{report.row_count:,}** rows × **{report.col_count}** columns). Activated **{len(report.sections)}** analytical modules and extracted **{len(report.all_insights)}** structured insights:",
    )
    lines = [intro, ""]
    for idx, ic in enumerate(report.all_insights, start=1):
        badge = {"critical": "🚨", "warning": "⚠️", "success": "✅", "info": "📌"}.get(ic.severity, "📌")
        lines.append(f"{idx}. {badge} **[{ic.module}] {ic.title}**")
        lines.append(f"   - **{tr(lang, '核心表现', 'Key Finding')}**: {ic.finding}")
        lines.append(f"   - **{tr(lang, '归因诊断', 'Root Cause')}**: {ic.root_cause}")
        lines.append(f"   - **{tr(lang, '落地动作', 'Recommended Action')}**: {ic.action}")
    if report.actionable_exports:
        export_desc = ", ".join(
            f"`{k}.csv` ({len(v):,} {tr(lang, '条', 'rows')})"
            for k, v in report.actionable_exports.items()
        )
        lines.append("")
        lines.append(
            tr(
                lang,
                f"📦 **已自动提取可落地业务人群包/异常清单**：{export_desc}，可直接交付业务运营或 CRM 系统执行闭环。",
                f"📦 **Actionable CSV Deliverables Ready**: {export_desc}, ready for direct CRM import or operational follow-up.",
            )
        )
    return "\n".join(lines)


def generate_llm_advisor_narrative(
    report: AnalysisReport,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
    business_context: str = "",
    skill: Optional[AnalysisSkill] = None,
) -> str:
    """Call an OpenAI-compatible LLM strictly grounded on verified deterministic stats JSON and optional Skill SOP."""
    from openai import OpenAI

    lang = report.lang
    payload = build_verified_stats_payload(report)
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    skill_block = ""
    if skill is not None:
        skill_block = (
            f"\n\n=== ACTIVE DOMAIN SKILL: {skill.name} ({skill.domain}) ===\n"
            f"Skill Description: {skill.description}\n"
            f"Skill SOP & Mandatory Instructions:\n{skill.instructions}\n"
            "=== END OF SKILL ===\n"
            "You MUST strictly adopt the persona, checklist, red-lines, and output report template defined in this Skill.\n"
        )

    if lang == "en":
        system_prompt = (
            "You are a Chief Business & Data Analyst. "
            "Write an executive analytical report in crisp English strictly grounded on the provided deterministic JSON summary.\n"
            "IRON RULES:\n"
            "1. NEVER invent, extrapolate, or alter any number not explicitly present in the input JSON.\n"
            "2. Format cleanly in Markdown."
            + skill_block
        )
        user_prompt = (
            f"Additional Business Context: {business_context or 'Standard business & statistical diagnostic review'}\n\n"
            f"Verified BizLens Deterministic JSON Summary:\n```json\n{payload_json}\n```"
        )
    else:
        system_prompt = (
            "你是一位资深首席数据分析师。"
            "请严格基于输入的【确定性统计引擎 JSON 结果】撰写一份专业深度的商业与统计诊断报告（使用简体中文）。\n"
            "铁律要求：\n"
            "1. 严禁编造、估算任何未在输入 JSON 中出现的数字！所有金额、比例、p值、相关性系数、人数必须 100% 忠实引用输入数据。\n"
            "2. 使用清晰的 Markdown 结构化排版。"
            + skill_block
        )
        user_prompt = (
            f"补充业务或数据背景：{business_context or '常规运营复盘与数据驱动诊断'}\n\n"
            f"以下是 BizLens 统计引擎精确计算出的结构化 JSON 数据：\n```json\n{payload_json}\n```"
        )

    client = OpenAI(api_key=api_key.strip(), base_url=base_url.strip() or None)
    resp = client.chat.completions.create(
        model=model.strip(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    narrative = resp.choices[0].message.content or ""
    if skill is not None:
        header_tag = tr(
            lang,
            f"> 🧠 **当前执行 Skill**：`{skill.name}`（领域：{skill.domain}）\n\n",
            f"> 🧠 **Active Analysis Skill**: `{skill.name}` (Domain: {skill.domain})\n\n",
        )
        narrative = header_tag + narrative
        report.active_skill_name = skill.name
    report.llm_narrative = narrative
    return narrative
