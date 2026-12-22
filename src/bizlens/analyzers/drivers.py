"""Multi-Dimensional Segment Comparison (ANOVA / Kruskal-Wallis) & Key Numeric Driver Engine."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisSection, InsightCard, SchemaMapping


PLOTLY_TEMPLATE = "plotly_white"


def _fmt_p(p: float) -> str:
    """p-values are never exactly 0; report the floor honestly."""
    return "<0.001" if p < 0.001 else f"={p:.4g}"


def run_driver_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Analyze cross-segment differences (ANOVA/Kruskal) and numeric key drivers for the core metric."""
    if not schema.metric or schema.metric not in df.columns:
        return None

    target_col = schema.metric
    work = df.copy()
    work["_target"] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=["_target"])
    if len(work) < 15 or work["_target"].nunique() < 2:
        return None

    excluded = {
        target_col,
        "_target",
        schema.user_id,
        schema.order_id,
        schema.timestamp,
        # Conversion / experiment-group / event columns are outcomes or
        # design variables, not explanatory drivers of the metric.
        # Including them produces tautological findings such as
        # "revenue is driven by converted".
        schema.conversion_col,
        schema.group_col,
        schema.event_col,
    }

    num_features = [
        c for c in df.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and not c.lower().endswith("id")
        and work[c].nunique(dropna=True) >= 2
    ]

    c_feat = tr(lang, "特征字段", "Feature")
    c_spear = tr(lang, "Spearman秩相关(ρ)", "Spearman ρ")
    c_pears = tr(lang, "Pearson线性相关(r)", "Pearson r")
    c_pval = tr(lang, "显著性 p-value", "p-value")
    c_dir = tr(lang, "驱动方向", "Direction")

    driver_rows: list[dict] = []
    for col in num_features:
        sub = work[[col, "_target"]].dropna()
        if len(sub) < 12 or sub[col].nunique() < 2:
            continue
        x = sub[col].astype(float)
        y = sub["_target"].astype(float)
        p_r, _ = stats.pearsonr(x, y)
        s_r, s_pval = stats.spearmanr(x, y)
        if np.isnan(s_r) or np.isnan(s_pval):
            continue
        best_r = float(s_r) if not np.isnan(s_r) else float(p_r)
        driver_rows.append(
            {
                c_feat: col,
                c_spear: round(float(s_r), 4),
                c_pears: round(float(p_r), 4),
                c_pval: round(float(s_pval), 5),
                c_dir: tr(lang, "正向驱动 (+)", "Positive (+)") if best_r >= 0 else tr(lang, "负向抑制 (-)", "Negative (-)"),
                "_abs": round(abs(best_r), 4),
            }
        )

    tables: dict[str, pd.DataFrame] = {}
    figures: dict[str, go.Figure] = {}
    kpis: dict[str, object] = {
        tr(lang, "目标分析字段", "Target Metric"): target_col,
        tr(lang, "有效样本数", "Valid Samples"): f"{len(work):,}",
        tr(lang, "目标全局均值", "Global Mean"): f"{float(work['_target'].mean()):,.2f}",
    }

    top_driver_msg = ""
    if driver_rows:
        driver_df = (
            pd.DataFrame(driver_rows)
            .sort_values("_abs", ascending=False)
            .drop(columns=["_abs"])
            .reset_index(drop=True)
        )
        tables[
            tr(
                lang,
                f"关键数值驱动因子排行 (目标: {target_col})",
                f"Key Numeric Drivers Ranking (Target: {target_col})",
            )
        ] = driver_df

        plot_d = driver_df.head(12).iloc[::-1]
        colors = ["#10B981" if v >= 0 else "#EF4444" for v in plot_d[c_spear]]
        fig_drv = go.Figure(
            go.Bar(
                x=plot_d[c_spear],
                y=plot_d[c_feat],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in plot_d[c_spear]],
                textposition="outside",
            )
        )
        fig_drv.update_layout(
            title=tr(
                lang,
                f"核心指标 `{target_col}` 关键影响因子排行 (Spearman 秩相关系数)",
                f"Top Influencing Features for `{target_col}` (Spearman Rank Correlation)",
            ),
            xaxis=dict(title=tr(lang, "Spearman 相关系数 ρ", "Spearman ρ"), range=[-1.15, 1.15]),
            yaxis=dict(title=tr(lang, "特征变量", "Feature")),
            template=PLOTLY_TEMPLATE,
            height=max(340, 34 * len(plot_d) + 120),
            margin=dict(t=55, b=45, l=110, r=45),
        )
        figures["key_numeric_drivers"] = fig_drv

        top_d = driver_df.iloc[0]
        kpis[tr(lang, "首要关联因子", "Top Correlated Feature")] = f"{top_d[c_feat]} (ρ={top_d[c_spear]:+.2f})"
        # With dozens of candidate features the largest |rho| is often
        # pure noise; say so instead of crowning a "strongest driver".
        corr_alpha = 0.05 / max(1, len(driver_df))
        weak = abs(float(top_d[c_spear])) < 0.1 or float(top_d[c_pval]) >= corr_alpha
        if weak:
            top_driver_msg = tr(
                lang,
                f"数值特征与 `{target_col}` 的关联整体较弱：相对最高的是 `{top_d[c_feat]}` (Spearman ρ={top_d[c_spear]:+.3f}, p{_fmt_p(float(top_d[c_pval]))})，效应量小/未通过多重比较校正，更可能是噪声而非真实驱动因子",
                f"Numeric features correlate only weakly with `{target_col}`: the largest is `{top_d[c_feat]}` (Spearman ρ={top_d[c_spear]:+.3f}, p{_fmt_p(float(top_d[c_pval]))}), a small effect that does not survive multiple-comparison correction and is likely noise",
            )
        else:
            top_driver_msg = tr(
                lang,
                f"数值特征中与 `{target_col}` 关联最强的是 `{top_d[c_feat]}` (Spearman ρ={top_d[c_spear]:+.3f}, p{_fmt_p(float(top_d[c_pval]))})",
                f"Strongest numeric driver for `{target_col}` is `{top_d[c_feat]}` (Spearman ρ={top_d[c_spear]:+.3f}, p{_fmt_p(float(top_d[c_pval]))})",
            )

    candidate_dims = [d for d in schema.dimensions if d not in excluded and work[d].nunique(dropna=True) <= 50]
    if len(candidate_dims) < 3:
        for col in df.columns:
            if col not in excluded and col not in candidate_dims:
                nu = work[col].nunique(dropna=True)
                if 2 <= nu <= 8:
                    candidate_dims.append(col)
                if len(candidate_dims) >= 5:
                    break

    c_cnt = tr(lang, "样本数", "Samples")
    c_mean = tr(lang, "均值", "Mean")
    c_med = tr(lang, "中位数", "Median")
    c_std = tr(lang, "标准差", "Std Dev")

    anova_rows: list[dict] = []
    best_seg_dim: Optional[str] = None
    best_seg_pval = 2.0
    best_seg_stats: Optional[pd.DataFrame] = None

    for dim in candidate_dims:
        if dim not in work.columns:
            continue
        sub = work[[dim, "_target"]].dropna()
        if sub.empty:
            continue
        grp_stats = (
            sub.groupby(dim, as_index=False)
            .agg(
                **{
                    c_cnt: ("_target", "count"),
                    c_mean: ("_target", "mean"),
                    c_med: ("_target", "median"),
                    c_std: ("_target", "std"),
                }
            )
        )
        grp_stats = grp_stats[grp_stats[c_cnt] >= 5].sort_values(c_mean, ascending=False).reset_index(drop=True)
        if len(grp_stats) < 2:
            continue

        valid_keys = set(grp_stats[dim].tolist())
        samples = [
            grp["_target"].astype(float).values
            for k, grp in sub.groupby(dim)
            if k in valid_keys and len(grp) >= 5
        ]
        if len(samples) < 2:
            continue

        try:
            f_stat, f_pval = stats.f_oneway(*samples)
            _, kw_pval = stats.kruskal(*samples)
        except Exception:  # noqa: BLE001
            continue

        kw_p = float(kw_pval) if not np.isnan(kw_pval) else 1.0
        f_p = float(f_pval) if not np.isnan(f_pval) else 1.0

        anova_rows.append(
            {
                tr(lang, "分组维度", "Dimension"): dim,
                tr(lang, "有效分组数", "Groups"): len(grp_stats),
                tr(lang, "最高均值组", "Highest Group"): f"{grp_stats.loc[0, dim]} ({grp_stats.loc[0, c_mean]:,.2f})",
                tr(lang, "最低均值组", "Lowest Group"): f"{grp_stats.iloc[-1][dim]} ({grp_stats.iloc[-1][c_mean]:,.2f})",
                tr(lang, "ANOVA F统计量", "ANOVA F-stat"): round(float(f_stat), 3) if not np.isnan(f_stat) else 0.0,
                "ANOVA p-value": round(f_p, 5),
                "Kruskal p-value": round(kw_p, 5),
                tr(lang, "组间差异显著性", "Significance"): (
                    tr(lang, "显著差异 ✅", "Significant ✅") if min(f_p, kw_p) < 0.05 else tr(lang, "无显著差异", "Not Significant")
                ),
            }
        )

        if kw_p < best_seg_pval:
            best_seg_pval = kw_p
            best_seg_dim = dim
            grp_stats[c_mean] = grp_stats[c_mean].round(2)
            grp_stats[c_med] = grp_stats[c_med].round(2)
            grp_stats[c_std] = grp_stats[c_std].round(2)
            best_seg_stats = grp_stats

    # Bonferroni correction: picking the smallest p across several tested
    # dimensions inflates false positives (~14% in 520-dataset ground-truth
    # testing at a nominal 5% level), so judge the winner against 0.05/n.
    seg_alpha = 0.05 / max(1, len(anova_rows))
    seg_msg = ""
    if anova_rows and best_seg_dim and best_seg_stats is not None:
        anova_df = pd.DataFrame(anova_rows).sort_values("Kruskal p-value", ascending=True).reset_index(drop=True)
        tables[
            tr(
                lang,
                "多维分群组间差异显著性检验 (ANOVA & Kruskal-Wallis)",
                "Cross-Segment Significance Test (ANOVA & Kruskal-Wallis)",
            )
        ] = anova_df
        tables[
            tr(
                lang,
                f"首要分化维度【{best_seg_dim}】分群统计明细",
                f"Segment Breakdown by [{best_seg_dim}]",
            )
        ] = best_seg_stats

        fig_seg = go.Figure(
            go.Bar(
                x=best_seg_stats[best_seg_dim].astype(str),
                y=best_seg_stats[c_mean],
                marker_color="#2563EB",
                text=[f"{v:,.2f} (n={n})" for v, n in zip(best_seg_stats[c_mean], best_seg_stats[c_cnt])],
                textposition="outside",
            )
        )
        fig_seg.update_layout(
            title=tr(
                lang,
                f"核心指标 `{target_col}` 按首要分化维度【{best_seg_dim}】分组均值对比",
                f"Mean `{target_col}` Comparison Across [{best_seg_dim}] Segments",
            ),
            xaxis=dict(title=best_seg_dim),
            yaxis=dict(
                title=tr(lang, f"{target_col} 均值", f"Mean {target_col}"),
                range=[0, max(1e-6, float(best_seg_stats[c_mean].max())) * 1.25],
            ),
            template=PLOTLY_TEMPLATE,
            height=390,
            margin=dict(t=60, b=50, l=50, r=30),
        )
        figures["segment_comparison"] = fig_seg

        kpis[
            tr(lang, "最大分化维度", "Top Differentiating Dim")
            if best_seg_pval < seg_alpha
            else tr(lang, "相对差异最大维度（不显著）", "Largest Relative Gap (Not Significant)")
        ] = best_seg_dim
        top_g = best_seg_stats.iloc[0]
        bot_g = best_seg_stats.iloc[-1]
        ratio = top_g[c_mean] / bot_g[c_mean] if bot_g[c_mean] > 0 else None
        ratio_zh = f"，最高组 `{top_g[best_seg_dim]}` 均值 ({top_g[c_mean]:,.2f}) 为最低组 `{bot_g[best_seg_dim]}` ({bot_g[c_mean]:,.2f}) 的 {ratio:.2f} 倍" if ratio else f"，最高组 `{top_g[best_seg_dim]}` 均值为 {top_g[c_mean]:,.2f}"
        ratio_en = f", where top group `{top_g[best_seg_dim]}` ({top_g[c_mean]:,.2f}) is {ratio:.2f}x the lowest group `{bot_g[best_seg_dim]}` ({bot_g[c_mean]:,.2f})" if ratio else f", led by `{top_g[best_seg_dim]}` (mean {top_g[c_mean]:,.2f})"
        if best_seg_pval < seg_alpha:
            seg_msg = tr(
                lang,
                f"跨维度检验显示【{best_seg_dim}】组间差异显著 (Kruskal p{_fmt_p(best_seg_pval)}){ratio_zh}",
                f"Segment differences are statistically significant across [{best_seg_dim}] (Kruskal p{_fmt_p(best_seg_pval)}){ratio_en}",
            )
        else:
            seg_msg = tr(
                lang,
                f"跨维度检验未发现显著组间差异：相对差异最大的【{best_seg_dim}】Kruskal p{_fmt_p(best_seg_pval)}，未达到多重比较校正后的显著性水平{ratio_zh}，该差距可能只是抽样波动",
                f"No statistically significant segment differences were found: the largest relative gap, across [{best_seg_dim}], has Kruskal p{_fmt_p(best_seg_pval)}, above the multiple-comparison-corrected threshold{ratio_en}, so the gap may be sampling noise",
            )

    if not tables and not figures:
        return None

    finding_parts = [p for p in (seg_msg, top_driver_msg) if p]
    insights = [
        InsightCard(
            module=tr(lang, "多维分群与关键驱动因子", "Segment & Key Drivers"),
            title=tr(
                lang,
                f"`{target_col}` 核心分化维度与关键驱动特征诊断",
                f"Key Drivers & Segment Differentiation for `{target_col}`",
            ),
            severity="success" if best_seg_pval < seg_alpha else "info",
            finding=tr(lang, "；", "; ").join(finding_parts) + tr(lang, "。", "."),
            root_cause=tr(
                lang,
                "通过单因素方差分析 (One-Way ANOVA)、Kruskal-Wallis 非参数秩和检验及 Spearman 单调相关系数矩阵交叉验证得出。",
                "Validated via One-Way ANOVA, non-parametric Kruskal-Wallis H-test, and Spearman rank correlation.",
            ),
            action=(
                tr(
                    lang,
                    f"建议将显著分化维度 `{best_seg_dim}` 与强相关特征作为分层运营、风控规则切分或预测建模的首选入模特征。",
                    f"Prioritize the significant segment dimension `{best_seg_dim}` and top-ranked correlated features for targeted segmentation, rule thresholds, or predictive modeling.",
                )
                if best_seg_pval < seg_alpha
                else tr(
                    lang,
                    "当前维度差异不显著，不建议据此做分层运营或规则切分；应先扩大样本、核对指标口径，或引入更有业务含义的分群变量再验证。",
                    "Segment differences are not significant, so do not base targeting or rule thresholds on them yet; collect more data, verify metric definitions, or test more meaningful segment variables first.",
                )
            ),
        )
    ]

    return AnalysisSection(
        key="drivers",
        title=tr(lang, "📊 多维分群显著性对比与关键驱动因子", "📊 Segment Significance & Key Drivers"),
        description=tr(
            lang,
            "基于 ANOVA / Kruskal-Wallis 检验识别组间差异最显著的维度，并量化影响核心指标的关键数值驱动因子。",
            "Identify statistically significant segment differences (ANOVA / Kruskal-Wallis) and top numeric drivers.",
        ),
        summary_kpis=kpis,
        tables=tables,
        figures=figures,
        insights=insights,
    )
