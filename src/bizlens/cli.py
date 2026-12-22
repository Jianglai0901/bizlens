"""Typer + Rich Command-Line Interface for BizLens."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from bizlens import __version__
from bizlens.core.loader import load_dataset
from bizlens.demo import generate_demo_orders
from bizlens.core.models import AnalysisReport, SchemaMapping
from bizlens.core.refinery import refine_path_to_dataframe, sanitize_dataframe_for_office
from bizlens.engine import run_one_click_analysis
from bizlens.exporters.csv_exporter import save_actionable_csvs
from bizlens.exporters.doc_exporter import save_docx_report, save_markdown_report
from bizlens.exporters.html_exporter import save_html_report
from bizlens.skills.manager import SkillManager


app = typer.Typer(
    name="bizlens",
    help="🔭 BizLens: 面向业务数据分析师的一键商业智能分析与报告导出工具",
    add_completion=False,
)
console = Console()


def _print_report_summary(report: AnalysisReport, saved_files: list[Path]) -> None:
    console.print()
    console.print(
        Panel.fit(
            f"[bold cyan]🔭 BizLens 一键分析完成[/bold cyan]\n"
            f"数据集: [bold]{report.dataset_name}[/bold] ({report.row_count:,} 行 × {report.col_count} 列) | "
            f"激活模块: [bold green]{len(report.sections)}[/bold green] 个 | "
            f"商业洞察: [bold yellow]{len(report.all_insights)}[/bold yellow] 条",
            border_style="blue",
        )
    )

    schema_tbl = Table(title="🧠 智能字段语义识别结果", show_header=True, header_style="bold magenta")
    schema_tbl.add_column("语义角色", style="cyan")
    schema_tbl.add_column("映射列名", style="white")
    s = report.schema
    role_pairs = [
        ("用户标识 (user_id)", s.user_id or "-"),
        ("时间字段 (timestamp)", s.timestamp or "-"),
        ("核心数值指标 (metric)", s.metric or "-"),
        ("商品/标的 (item_id)", s.item_id or "-"),
        ("拆解维度 (dimensions)", ", ".join(s.dimensions) if s.dimensions else "-"),
        ("漏斗事件 (event_col)", s.event_col or "-"),
        ("实验分组 (group_col)", s.group_col or "-"),
        ("二元转化 (conversion_col)", s.conversion_col or "-"),
    ]
    for r_name, r_val in role_pairs:
        schema_tbl.add_row(r_name, r_val)
    console.print(schema_tbl)

    console.print("\n[bold]💡 核心商业洞察摘要：[/bold]")
    for idx, ic in enumerate(report.all_insights, start=1):
        color = {"critical": "red", "warning": "yellow", "success": "green", "info": "cyan"}.get(ic.severity, "cyan")
        console.print(f"  [{color}]{idx}. [{ic.module}] {ic.title}[/{color}]")
        console.print(f"     • 表现: {ic.finding}")
        console.print(f"     • 建议: {ic.action}")

    out_tbl = Table(title="📦 已导出交付物清单", show_header=True, header_style="bold green")
    out_tbl.add_column("文件类型", style="green")
    out_tbl.add_column("输出路径", style="white")
    for fp in saved_files:
        out_tbl.add_row(fp.suffix.upper().lstrip("."), str(fp.resolve()))
    console.print()
    console.print(out_tbl)


def _export_all_to_dir(report: AnalysisReport, out_dir: Path, offline_html: bool = True) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = report.dataset_name
    saved: list[Path] = []
    saved.append(save_html_report(report, out_dir / f"{prefix}_interactive_report.html", offline_bundle=offline_html))
    saved.append(save_markdown_report(report, out_dir / f"{prefix}_business_review.md"))
    saved.append(save_docx_report(report, out_dir / f"{prefix}_business_review.docx"))
    saved.extend(save_actionable_csvs(report, out_dir / "actionable_lists"))
    manifest_path = out_dir / f"{prefix}_run_manifest.json"
    manifest_path.write_text(
        json.dumps(report.run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    saved.append(manifest_path)
    return saved


@app.command("analyze")
def analyze_cmd(
    file_path: Path = typer.Argument(..., help="待分析的数据文件、文件夹或 UCI .zip 压缩包路径"),
    output: Path = typer.Option(Path("./reports"), "--output", "-o", help="分析报告与人群包输出目录"),
    lang: str = typer.Option("zh", "--lang", "-l", help="报告输出语言: zh (简体中文) | en (English)"),
    offline_html: bool = typer.Option(True, "--offline-html/--cdn-html", help="是否内嵌离线 Plotly.js (默认内嵌，断网可看)"),
    mapping: Optional[Path] = typer.Option(None, "--mapping", help="字段映射 JSON 文件（跳过自动识别，复用已确认口径）"),
    save_mapping: Optional[Path] = typer.Option(None, "--save-mapping", help="将本次字段映射保存为 JSON 供复用"),
    max_rows: int = typer.Option(200_000, "--max-rows", help="大表采样上限行数（0 表示不采样、全量分析）"),
    funnel_stages: Optional[Path] = typer.Option(None, "--funnel-stages", help="自定义漏斗阶段词表 JSON（关键词组数组，按漏斗顺序）"),
) -> None:
    """对本地 CSV / Excel / Parquet 或原始杂乱文件夹/.zip 包执行自动规整与一键商业分析。"""
    norm_lang = "en" if lang.strip().lower().startswith("en") else "zh"
    try:
        if file_path.is_dir() or file_path.suffix.lower() not in (".csv", ".xlsx", ".xls", ".parquet"):
            df, _, name = refine_path_to_dataframe(file_path)
        else:
            df, name = load_dataset(file_path)
    except Exception as exc:  # noqa: BLE001 - friendly CLI error, no traceback
        console.print(f"[bold red]❌ 无法读取数据文件 {file_path}: {exc}[/bold red]")
        raise typer.Exit(code=1) from None
    schema = None
    if mapping is not None:
        try:
            schema = SchemaMapping.from_dict(json.loads(mapping.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001 - friendly CLI error, no traceback
            console.print(f"[bold red]❌ 字段映射文件无效 {mapping}: {exc}[/bold red]")
            raise typer.Exit(code=1) from None
    stage_keywords = None
    if funnel_stages is not None:
        try:
            stage_keywords = json.loads(funnel_stages.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - friendly CLI error
            console.print(f"[bold red]❌ 漏斗词表文件无效 {funnel_stages}: {exc}[/bold red]")
            raise typer.Exit(code=1) from None
    report = run_one_click_analysis(df, dataset_name=name, schema=schema, lang=norm_lang, max_rows=max_rows or None, funnel_stage_keywords=stage_keywords)
    if save_mapping is not None:
        save_mapping.parent.mkdir(parents=True, exist_ok=True)
        save_mapping.write_text(
            json.dumps(report.schema.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    saved = _export_all_to_dir(report, output, offline_html=offline_html)
    _print_report_summary(report, saved)


@app.command("refine")
def refine_cmd(
    input_path: Path = typer.Argument(..., help="原始数据集文件夹、UCI .zip 压缩包或无表头 .data 文件路径"),
    output: Path = typer.Option(Path("./cleaned_dataset.csv"), "--output", "-o", help="规整后的标准 CSV/Parquet 输出文件路径"),
    neg9_as_na: bool = typer.Option(False, "--neg9-na", help="是否将 -9 / -9.0 / -999 识别为缺失值"),
) -> None:
    """【中间规整工具】将杂乱的 UCI 文件夹 / .zip / 无表头 .data + .names 一键清洗合并为标准目标 CSV/Parquet。"""
    try:
        df, res, _ = refine_path_to_dataframe(input_path, treat_negative_nine_as_na=neg9_as_na)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]❌ 无法规整数据 {input_path}: {exc}[/bold red]")
        raise typer.Exit(code=1) from None
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() in (".parquet", ".pq"):
        df.to_parquet(output, index=False)
    elif output.suffix.lower() in (".xlsx", ".xls"):
        sanitize_dataframe_for_office(df).to_excel(output, index=False)
    else:
        df.to_csv(output, index=False, encoding="utf-8-sig")

    console.print(
        Panel.fit(
            f"[bold green]🛠️ 原始数据一键规整完成[/bold green]\n"
            f"合并有效分表: [bold]{len(res.clusters[0].tables)}[/bold] 张 | "
            f"自动过滤杂项文件: [bold yellow]{len(res.skipped_files)}[/bold yellow] 个\n"
            f"输出规模: [bold cyan]{len(df):,} 行 × {df.shape[1]} 列[/bold cyan] | "
            f"字段来源: {res.clusters[0].column_source}\n"
            f"目标文件: [underline]{output.resolve()}[/underline]",
            border_style="green",
        )
    )


@app.command("demo")
def demo_cmd(
    output: Path = typer.Option(Path("./demo_reports"), "--output", "-o", help="演示报告输出目录"),
    lang: str = typer.Option("zh", "--lang", "-l", help="报告输出语言: zh | en"),
) -> None:
    """零准备演示：用内置电商订单数据跑完整分析并导出全部交付物。"""
    norm_lang = "en" if lang.strip().lower().startswith("en") else "zh"
    df = generate_demo_orders()
    report = run_one_click_analysis(df, dataset_name="demo_ecommerce_orders", lang=norm_lang)
    saved = _export_all_to_dir(report, output)
    _print_report_summary(report, saved)


@app.command("ui")
def ui_cmd(
    port: int = typer.Option(8501, "--port", "-p", help="Streamlit Web 服务端口"),
    headless: bool = typer.Option(False, "--headless", help="无头模式（不自动弹出浏览器）"),
) -> None:
    """启动 BizLens 交互式 Streamlit Web 分析工作台。"""
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])
    console.print(f"[bold green]🚀 正在启动 BizLens Web 工作台 (http://localhost:{port}) ...[/bold green]")
    subprocess.run(cmd, check=True)


@app.command("skills")
def skills_cmd() -> None:
    """查看本地 skills/ 目录下所有已配置的分析 Skill 技能列表。"""
    mgr = SkillManager()
    skills = mgr.list_skills()
    tbl = Table(title="🧠 BizLens 本地分析 Skill 技能库", show_header=True, header_style="bold cyan")
    tbl.add_column("Skill ID", style="green", no_wrap=True)
    tbl.add_column("名称", style="white")
    tbl.add_column("适用领域", style="yellow")
    tbl.add_column("核心能力说明", style="white")
    for sk in skills:
        tbl.add_row(sk.skill_id, sk.name, sk.domain, sk.description)
    console.print(tbl)


@app.command("version")
def version_cmd() -> None:
    """查看 BizLens 当前版本号。"""
    console.print(f"BizLens version [bold cyan]{__version__}[/bold cyan]")


if __name__ == "__main__":
    app()
