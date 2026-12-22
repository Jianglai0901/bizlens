"""Actionable CSV audience/anomaly package exporter and One-Click ZIP deliverable bundler."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Union
import zipfile

from bizlens.core.models import AnalysisReport
from bizlens.exporters.doc_exporter import render_docx_bytes, render_markdown_report
from bizlens.exporters.html_exporter import render_html_report


def save_actionable_csvs(report: AnalysisReport, output_dir: Union[str, Path]) -> list[Path]:
    """Export all actionable business CSV tables with UTF-8-SIG BOM for Excel compatibility."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for name, df in report.actionable_exports.items():
        if df.empty:
            continue
        csv_path = out_dir / f"{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        saved.append(csv_path)

    return saved


def build_all_in_one_zip(report: AnalysisReport, offline_html: bool = True) -> bytes:
    """Bundle HTML report, Markdown report, Word (.docx) report, and all actionable CSVs into a single ZIP."""
    buf = BytesIO()
    prefix = report.dataset_name or "bizlens_report"

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}_interactive_report.html", render_html_report(report, offline_bundle=offline_html))
        zf.writestr(f"{prefix}_business_review.md", render_markdown_report(report))
        zf.writestr(f"{prefix}_business_review.docx", render_docx_bytes(report))

        for name, df in report.actionable_exports.items():
            if not df.empty:
                csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
                zf.writestr(f"actionable_lists/{name}.csv", csv_bytes)

    return buf.getvalue()
