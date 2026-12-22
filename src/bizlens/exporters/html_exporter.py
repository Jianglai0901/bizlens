"""Self-contained interactive offline HTML report exporter using Jinja2 & Plotly (Bilingual zh/en)."""

from __future__ import annotations

from pathlib import Path
from typing import Union
from jinja2 import Template
import plotly.io as pio

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisReport


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="{{ html_lang }}">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{{ labels.page_title }} - {{ report.dataset_name }}</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #2563eb;
      --border: #e2e8f0;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    .container { max-width: 1240px; margin: 0 auto; padding: 28px 20px 64px; }
    .hero {
      background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 60%, #0ea5e9 100%);
      color: #fff;
      border-radius: 16px;
      padding: 28px 32px;
      margin-bottom: 24px;
      box-shadow: 0 10px 25px rgba(37, 99, 235, 0.18);
    }
    .hero h1 { margin: 0 0 8px; font-size: 26px; font-weight: 700; }
    .hero .meta { font-size: 14px; opacity: 0.9; display: flex; flex-wrap: wrap; gap: 18px; }
    .section-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 24px 26px;
      margin-bottom: 24px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .section-card h2 {
      margin: 0 0 6px;
      font-size: 20px;
      color: #1e293b;
      border-left: 4px solid var(--primary);
      padding-left: 12px;
    }
    .section-desc { color: var(--muted); font-size: 14px; margin: 0 0 18px; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi-box {
      background: #f1f5f9;
      border-radius: 10px;
      padding: 14px 16px;
      border: 1px solid #e2e8f0;
    }
    .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
    .kpi-val { font-size: 20px; font-weight: 700; color: #0f172a; }
    .insight-box {
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 18px;
      border-left: 5px solid #2563eb;
      background: #eff6ff;
    }
    .insight-box.warning { border-left-color: #f59e0b; background: #fffbeb; }
    .insight-box.critical { border-left-color: #ef4444; background: #fef2f2; }
    .insight-box.success { border-left-color: #10b981; background: #ecfdf5; }
    .insight-title { font-weight: 700; font-size: 15px; margin-bottom: 8px; }
    .insight-item { font-size: 14px; margin: 4px 0; }
    .chart-wrap {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      margin-bottom: 18px;
      background: #fff;
    }
    .table-wrap { overflow-x: auto; margin-top: 12px; margin-bottom: 16px; }
    .table-title { font-size: 14px; font-weight: 600; margin: 12px 0 8px; color: #334155; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      border: 1px solid var(--border);
      padding: 8px 10px;
      text-align: left;
      white-space: nowrap;
    }
    th { background: #f8fafc; font-weight: 600; color: #334155; }
    tr:nth-child(even) td { background: #fcfcfd; }
    .llm-box {
      background: #faf5ff;
      border: 1px solid #e9d5ff;
      border-left: 5px solid #8b5cf6;
      border-radius: 12px;
      padding: 18px 22px;
      white-space: pre-wrap;
      font-size: 14px;
    }
    .footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 36px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <h1>{{ labels.hero_title }}</h1>
      <div class="meta">
        <span>📁 {{ labels.dataset }}: <strong>{{ report.dataset_name }}</strong></span>
        <span>📊 {{ labels.scale }}: <strong>{{ labels.scale_val }}</strong></span>
        <span>🧩 {{ labels.modules }}: <strong>{{ sections|length }}</strong></span>
        <span>🕒 {{ labels.generated }}: <strong>{{ report.generated_at }}</strong></span>
      </div>
    </div>

    {% if report.llm_narrative %}
    <div class="section-card">
      <h2>{{ labels.llm_title }}</h2>
      <p class="section-desc">{{ labels.llm_desc }}</p>
      <div class="llm-box">{{ report.llm_narrative }}</div>
    </div>
    {% endif %}

    {% for sec in sections %}
    <div class="section-card">
      <h2>{{ sec.title }}</h2>
      <p class="section-desc">{{ sec.description }}</p>

      {% if sec.kpis %}
      <div class="kpi-grid">
        {% for k, v in sec.kpis.items() %}
        <div class="kpi-box">
          <div class="kpi-label">{{ k }}</div>
          <div class="kpi-val">{{ v }}</div>
        </div>
        {% endfor %}
      </div>
      {% endif %}

      {% for ic in sec.insights %}
      <div class="insight-box {{ ic.severity }}">
        <div class="insight-title">💡 {{ ic.title }}</div>
        <div class="insight-item"><strong>📊 {{ labels.finding }}：</strong>{{ ic.finding }}</div>
        <div class="insight-item"><strong>🔍 {{ labels.cause }}：</strong>{{ ic.root_cause }}</div>
        <div class="insight-item"><strong>🎯 {{ labels.action }}：</strong>{{ ic.action }}</div>
      </div>
      {% endfor %}

      {% for chart_html in sec.charts %}
      <div class="chart-wrap">{{ chart_html | safe }}</div>
      {% endfor %}

      {% for t_name, t_html in sec.tables %}
      <div class="table-title">📋 {{ t_name }}</div>
      <div class="table-wrap">{{ t_html | safe }}</div>
      {% endfor %}
    </div>
    {% endfor %}

    <div class="footer">
      Generated by <strong>BizLens</strong> (Open-Source Automated Business Analytics Engine)
    </div>
  </div>
</body>
</html>
"""


def render_html_report(report: AnalysisReport, offline_bundle: bool = True) -> str:
    """Render self-contained interactive HTML report string in report.lang."""
    lang = report.lang
    plotly_included = False
    rendered_sections: list[dict] = []

    for sec in report.sections.values():
        charts_html: list[str] = []
        for fig in sec.figures.values():
            if not plotly_included:
                include_js: Union[bool, str] = True if offline_bundle else "cdn"
                plotly_included = True
            else:
                include_js = False
            charts_html.append(
                pio.to_html(fig, full_html=False, include_plotlyjs=include_js, config={"responsive": True})
            )

        tables_html: list[tuple[str, str]] = []
        for t_name, t_df in sec.tables.items():
            tables_html.append(
                (t_name, t_df.head(30).to_html(index=False, border=0, na_rep="-"))
            )

        rendered_sections.append(
            {
                "title": sec.title,
                "description": sec.description,
                "kpis": sec.summary_kpis,
                "insights": sec.insights,
                "charts": charts_html,
                "tables": tables_html,
            }
        )

    labels = {
        "page_title": tr(lang, "BizLens 商业智能分析报告", "BizLens Business Intelligence Report"),
        "hero_title": tr(lang, "🔭 BizLens 一键商业智能诊断报告", "🔭 BizLens Automated Analytics Report"),
        "dataset": tr(lang, "数据集", "Dataset"),
        "scale": tr(lang, "数据规模", "Shape"),
        "scale_val": tr(
            lang,
            f"{report.row_count:,} 行 × {report.col_count} 列",
            f"{report.row_count:,} rows × {report.col_count} cols",
        ),
        "modules": tr(lang, "激活模块", "Active Modules"),
        "generated": tr(lang, "生成时间", "Generated At"),
        "llm_title": tr(lang, "🤖 AI 首席商业顾问高管诊断备忘录", "🤖 AI Chief Business Advisor Strategy Memo"),
        "llm_desc": tr(
            lang,
            "严格基于确定性统计指标摘要生成（零幻觉口径约束）",
            "Strictly grounded on verified deterministic statistics (zero hallucination)",
        ),
        "finding": tr(lang, "核心表现", "Key Finding"),
        "cause": tr(lang, "归因诊断", "Root Cause"),
        "action": tr(lang, "落地建议", "Recommended Action"),
    }

    tmpl = Template(HTML_TEMPLATE)
    return tmpl.render(
        report=report,
        sections=rendered_sections,
        html_lang="en" if lang == "en" else "zh-CN",
        labels=labels,
    )


def save_html_report(report: AnalysisReport, path: Union[str, Path], offline_bundle: bool = True) -> Path:
    """Save interactive HTML report to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_html_report(report, offline_bundle=offline_bundle)
    out.write_text(html_str, encoding="utf-8")
    return out
