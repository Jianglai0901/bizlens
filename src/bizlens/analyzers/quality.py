"""Data Quality Health Scoring, Column Profiling, Outlier Detection, and Correlation Engine."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisSection, InsightCard, SchemaMapping


PLOTLY_TEMPLATE = "plotly_white"


def run_quality_analysis(df: pd.DataFrame, schema: SchemaMapping, lang: str = "zh") -> AnalysisSection:
    """Audit dataset completeness, duplicates, IQR outliers, and numeric correlations."""
    n_rows, n_cols = df.shape
    if n_cols == 0:
        return AnalysisSection(
            key="quality",
            title=tr(lang, "🩺 数据质量体检", "🩺 Data Quality Audit"),
            description=tr(lang, "空数据集，无可分析字段。", "Empty dataset: no columns to analyse."),
            summary_kpis={tr(lang, "总记录行数", "Rows"): f"{n_rows:,}",
                          tr(lang, "字段总数", "Columns"): 0},
            insights=[InsightCard(
                module=tr(lang, "数据质量体检", "Data Quality Audit"),
                title=tr(lang, "数据集为空", "Dataset is empty"),
                finding=tr(lang, "未检测到任何字段，请确认文件内容与表头是否正确。",
                           "No columns detected; please check the file and its header row."),
                root_cause=tr(lang, "文件为空或表头缺失。", "The file is empty or has no header."),
                action=tr(lang, "重新导出带表头的数据文件后再分析。",
                          "Re-export the data with a header row and retry."),
                severity="warning",
            )],
        )
    total_cells = max(1, n_rows * n_cols)
    total_missing = int(df.isna().sum().sum())
    missing_rate = total_missing / total_cells
    dup_rows = int(df.duplicated().sum())
    dup_rate = dup_rows / max(1, n_rows)

    c_col = tr(lang, "字段名", "Column")
    c_dtype = tr(lang, "数据类型", "Data Type")
    c_miss = tr(lang, "缺失数", "Missing")
    c_missp = tr(lang, "缺失率(%)", "Missing (%)")
    c_uniq = tr(lang, "唯一值数", "Unique")
    c_zero = tr(lang, "零值数", "Zeros")
    c_neg = tr(lang, "负值数", "Negatives")
    c_out = tr(lang, "极端异常值数", "Extreme Outliers")
    c_dist = tr(lang, "分布摘要", "Summary")

    col_records: list[dict] = []
    outlier_mask_total = pd.Series(False, index=df.index)
    outlier_reasons = pd.Series("", index=df.index, dtype="object")
    numeric_cols: list[str] = []

    for col in df.columns:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_pct = round(miss_cnt / max(1, n_rows) * 100, 2)
        nunique = int(s.nunique(dropna=True))
        dtype_str = str(s.dtype)

        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        zero_cnt = int((s == 0).sum()) if is_num else 0
        neg_cnt = int((s < 0).sum()) if is_num else 0
        out_cnt = 0
        stats_summary = "-"

        if is_num and nunique > 2:
            numeric_cols.append(col)
            clean_s = s.dropna().astype(float)
            if not clean_s.empty:
                q1 = float(clean_s.quantile(0.25))
                q3 = float(clean_s.quantile(0.75))
                iqr = q3 - q1
                mean_val = float(clean_s.mean())
                med_val = float(clean_s.median())
                stats_summary = tr(
                    lang,
                    f"均值={mean_val:,.2f} | 中位数={med_val:,.2f}",
                    f"Mean={mean_val:,.2f} | Median={med_val:,.2f}",
                )
                if iqr > 0 and not col.lower().endswith("id"):
                    upper = q3 + 3.0 * iqr
                    lower = q1 - 3.0 * iqr
                    col_out_mask = (s < lower) | (s > upper)
                    out_cnt = int(col_out_mask.sum())
                    if out_cnt > 0:
                        outlier_mask_total = outlier_mask_total | col_out_mask.fillna(False)
                        flagged_idx = df.index[col_out_mask.fillna(False)]
                        reason_txt = tr(
                            lang,
                            f"{col}超3倍IQR([{lower:,.1f}, {upper:,.1f}]); ",
                            f"{col} outside 3xIQR ([{lower:,.1f}, {upper:,.1f}]); ",
                        )
                        outlier_reasons.loc[flagged_idx] = outlier_reasons.loc[flagged_idx] + reason_txt
        else:
            top_vals = s.dropna().astype(str).value_counts().head(2)
            if not top_vals.empty:
                stats_summary = " / ".join(f"{k}({v})" for k, v in top_vals.items())

        col_records.append(
            {
                c_col: col,
                c_dtype: dtype_str,
                c_miss: miss_cnt,
                c_missp: miss_pct,
                c_uniq: nunique,
                c_zero: zero_cnt,
                c_neg: neg_cnt,
                c_out: out_cnt,
                c_dist: stats_summary,
            }
        )

    profile_df = pd.DataFrame(col_records)
    outlier_row_cnt = int(outlier_mask_total.sum())
    outlier_row_rate = outlier_row_cnt / max(1, n_rows)

    penalty_missing = min(40.0, missing_rate * 250.0)
    penalty_dup = min(25.0, dup_rate * 200.0)
    penalty_outlier = min(20.0, outlier_row_rate * 150.0)
    health_score = round(max(0.0, 100.0 - penalty_missing - penalty_dup - penalty_outlier), 1)

    figures: dict[str, go.Figure] = {}

    fig_health = go.Figure()
    completeness = [round(100.0 - r[c_missp], 2) for r in col_records]
    col_names = [r[c_col] for r in col_records]
    fig_health.add_trace(
        go.Bar(
            x=col_names,
            y=completeness,
            name=tr(lang, "字段完整率 (%)", "Completeness (%)"),
            marker_color="#2563EB",
            text=[f"{v:.1f}%" for v in completeness],
            textposition="outside",
        )
    )
    fig_health.update_layout(
        title=tr(lang, "各字段数据完整率概览 (%)", "Column Data Completeness (%)"),
        yaxis=dict(title=tr(lang, "完整率 (%)", "Completeness (%)"), range=[0, 112]),
        xaxis=dict(title=tr(lang, "字段", "Column")),
        template=PLOTLY_TEMPLATE,
        height=380,
        margin=dict(t=55, b=45, l=45, r=25),
    )
    figures["column_completeness"] = fig_health

    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True).round(3)
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns.tolist(),
                y=corr_matrix.index.tolist(),
                colorscale="RdBu_r",
                zmin=-1,
                zmax=1,
                text=corr_matrix.values,
                texttemplate="%{text:.2f}",
            )
        )
        fig_corr.update_layout(
            title=tr(lang, "数值指标皮尔逊相关性热力图", "Numeric Feature Pearson Correlation Heatmap"),
            template=PLOTLY_TEMPLATE,
            height=400,
            margin=dict(t=55, b=45, l=45, r=25),
        )
        figures["numeric_correlation"] = fig_corr

    exports: dict[str, pd.DataFrame] = {}
    if outlier_row_cnt > 0:
        anomaly_df = df.loc[outlier_mask_total].copy()
        anomaly_df["anomaly_reason"] = outlier_reasons.loc[outlier_mask_total].str.rstrip("; ")
        exports["quality_outlier_records"] = anomaly_df.head(1000)

    high_miss_cols = profile_df[profile_df[c_missp] > 5.0][c_col].tolist()
    outlier_cols = profile_df[profile_df[c_out] > 0][c_col].tolist()

    severity = "success" if health_score >= 90 else ("warning" if health_score >= 75 else "critical")
    cause_parts: list[str] = []
    if high_miss_cols:
        cause_parts.append(
            tr(
                lang,
                f"高缺失字段 (>5%): {', '.join(high_miss_cols)}",
                f"High-missingness columns (>5%): {', '.join(high_miss_cols)}",
            )
        )
    if dup_rows > 0:
        cause_parts.append(
            tr(
                lang,
                f"存在 {dup_rows:,} 条完全重复记录 ({dup_rate*100:.2f}%)",
                f"Detected {dup_rows:,} duplicate rows ({dup_rate*100:.2f}%)",
            )
        )
    if outlier_cols:
        cause_parts.append(
            tr(
                lang,
                f"存在超 3 倍 IQR 极端值字段: {', '.join(outlier_cols)}（共 {outlier_row_cnt:,} 行）",
                f"Extreme 3xIQR outliers found in: {', '.join(outlier_cols)} ({outlier_row_cnt:,} rows)",
            )
        )
    if not cause_parts:
        cause_parts.append(
            tr(
                lang,
                "全表无显著缺失、重复或极端离群脏数据，底层数据质量极佳。",
                "No significant missing values, duplicates, or extreme outliers detected.",
            )
        )

    if outlier_row_cnt > 0 or total_missing > 0:
        action_msg = tr(
            lang,
            "建模与汇报前建议优先核查已导出的《异常离群明细表 (quality_outlier_records.csv)》，区分属于【大促大单/团购真实极值】还是【埋点/录入脏数据】；缺失维度列建议归入“未知”分组避免漏算大盘。",
            "Inspect the exported `quality_outlier_records.csv` to separate true high-value anomalies from data entry errors, and bucket missing categorical dimensions as 'Unknown' to avoid dropping totals.",
        )
    else:
        action_msg = tr(
            lang,
            "数据质量达标，可直接进入下游业务指标拆解与统计显著性建模。",
            "Data hygiene is solid; proceed directly to downstream business attribution and statistical modeling.",
        )

    insights = [
        InsightCard(
            module=tr(lang, "数据质量体检", "Data Quality Audit"),
            title=tr(
                lang,
                f"数据集健康度评分：{health_score} / 100 分",
                f"Dataset Health Score: {health_score} / 100",
            ),
            severity=severity,
            finding=tr(
                lang,
                f"共扫描 {n_rows:,} 行 × {n_cols} 列，总体单元缺失率 {missing_rate*100:.2f}%，重复率 {dup_rate*100:.2f}%，极端异常记录 {outlier_row_cnt:,} 行。",
                f"Scanned {n_rows:,} rows × {n_cols} columns: overall cell missingness {missing_rate*100:.2f}%, duplicate rate {dup_rate*100:.2f}%, and {outlier_row_cnt:,} extreme outlier rows.",
            ),
            root_cause=tr(lang, "；", "; ").join(cause_parts),
            action=action_msg,
        )
    ]

    return AnalysisSection(
        key="quality",
        title=tr(lang, "🩺 数据质量体检与字段探查", "🩺 Data Quality & Profiling"),
        description=tr(
            lang,
            "自动化审计缺失率、重复行、极端离群值（3×IQR）与数值变量相关性。",
            "Automated audit of completeness, duplicate rows, extreme 3xIQR outliers, and numeric correlations.",
        ),
        summary_kpis={
            tr(lang, "数据健康分", "Health Score"): f"{health_score}/100",
            tr(lang, "总记录行数", "Total Rows"): f"{n_rows:,}",
            tr(lang, "字段总数", "Columns"): n_cols,
            tr(lang, "总体缺失率", "Missing Rate"): f"{missing_rate*100:.2f}%",
            tr(lang, "极端异常行数", "Outlier Rows"): f"{outlier_row_cnt:,}",
        },
        tables={tr(lang, "字段级数据质量审计表", "Column-Level Data Quality Audit"): profile_df},
        figures=figures,
        insights=insights,
        actionable_exports=exports,
    )
