"""Time-Series Trend Monitoring & Multi-Dimensional Metric Attribution Engine."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisSection, InsightCard, SchemaMapping
from bizlens.core.dates import parse_datetime_series, safe_span_days
from bizlens.core.anomaly import detect_anomalies
import re

# Level/rate metrics must be averaged, never summed across time: summing
# daily closes invents a fake crash when the last month is incomplete
# (S&P 500 "fell" 27% in real-data round 2). Order amounts still sum.
_LEVEL_PATTERNS = [
    r"(^|_)(close|open|high|low|price|rate|ratio|share|prevalence|temperature)($|_)",
    r"(%|per capita|per 100|per 1,000|average|mean)",
    r"(收盘|开盘|最高价|最低价|价格|汇率|净值|利率|准备金率|调整后|占比|患病率|人均|平均|气温|温度|涨跌幅|基准价|震级|指数)",
    r"(^|_)(magnitude|vix|yield|spread|pm2_?5|aqi|concentration)($|_)",
]


def _is_level_metric(metric_col: str) -> bool:
    low = metric_col.lower()
    return any(re.search(pat, low) for pat in _LEVEL_PATTERNS)


def _panel_entity_col(df: pd.DataFrame, schema: SchemaMapping) -> Optional[str]:
    for col in list(schema.dimensions) + list(df.columns):
        if col in df.columns and re.fullmatch(r"(entity|country|country_name|国家|国家名称|实体)", str(col).strip(), flags=re.IGNORECASE):
            if df[col].nunique(dropna=True) >= 5:
                return col
    return None


PLOTLY_TEMPLATE = "plotly_white"


def run_attribution_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Aggregate time trends and decompose Period-over-Period changes across business dimensions."""
    if not schema.timestamp or not schema.metric:
        return None

    ts_col = schema.timestamp
    metric_col = schema.metric

    work = df.copy()
    work["_dt"] = parse_datetime_series(work[ts_col])
    if getattr(work["_dt"].dtype, "tz", None) is not None:
        work["_dt"] = work["_dt"].dt.tz_localize(None)
    work["_val"] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=["_dt"])
    if work.empty or work["_val"].abs().sum(skipna=True) == 0:
        # All-missing / all-zero metric: a trend of zeros is not a finding.
        return None

    span_days = safe_span_days(work["_dt"])
    if span_days >= 75:
        freq_zh, freq_en = "月度", "Monthly"
        work["_period"] = work["_dt"].dt.to_period("M").astype(str)
    elif span_days >= 21:
        freq_zh, freq_en = "周度", "Weekly"
        work["_period"] = work["_dt"].dt.to_period("W").apply(lambda p: str(p.start_time.date()))
    else:
        freq_zh, freq_en = "日度", "Daily"
        work["_period"] = work["_dt"].dt.strftime("%Y-%m-%d")
    freq_label = tr(lang, freq_zh, freq_en)

    work["_day"] = work["_dt"].dt.date

    panel_col = _panel_entity_col(work, schema)
    # Single-observation-per-day series (FRED VIX, FX, gold benchmark,
    # hourly air quality aggregated daily) are level series whatever the
    # column is named: summing them across a month invents a trend.
    _rows_per_day = work.groupby("_day").size().median() if len(work) else 0
    _single_series = (
        not schema.user_id and not schema.order_id and _rows_per_day <= 2
    )
    level_mode = _is_level_metric(metric_col) or panel_col is not None or _single_series
    agg_func = "mean" if level_mode else "sum"
    agg_zh = "均值" if level_mode else "总额"
    agg_en = "Mean" if level_mode else "Total"
    agg_dict: dict = {
        "metric_sum": ("_val", agg_func),
        "record_cnt": ("_val", "count"),
        "active_days": ("_day", "nunique"),
    }
    if panel_col:
        agg_dict["entity_cnt"] = (panel_col, "nunique")
    if schema.user_id and schema.user_id in work.columns:
        agg_dict["unique_users"] = (schema.user_id, "nunique")

    trend_df = work.groupby("_period", as_index=False).agg(**agg_dict).sort_values("_period").reset_index(drop=True)
    # Periods whose metric is entirely missing produce NaN totals and
    # "nan%" headlines; they carry no trend information.
    trend_df = trend_df.dropna(subset=["metric_sum"]).reset_index(drop=True)
    if len(trend_df) < 2:
        return None

    c_pop_delta = tr(lang, "环比变化额", "PoP Delta")
    c_pop_pct = tr(lang, "环比增长率(%)", "PoP Growth (%)")
    trend_df[c_pop_delta] = trend_df["metric_sum"].diff().round(2)
    trend_df[c_pop_pct] = (trend_df["metric_sum"].pct_change() * 100.0).replace([np.inf, -np.inf], np.nan).round(2)

    median_days = float(trend_df["active_days"].median())
    curr_idx = len(trend_df) - 1
    # Drop trailing incomplete period: comparing a partial month sum to a
    # full month invents a crash (daily views to Dec 21 vs November), and
    # a panel period covering few entities invents a trend (diabetes
    # +791% from coverage growth alone).
    while curr_idx >= 2 and freq_zh != "日度":
        last = trend_df.iloc[curr_idx]
        # Only judge completeness when a typical period has several
        # active days; annual data aggregated monthly has median 1 and
        # must not walk curr_idx back to the first periods (round 3:
        # life expectancy compared 1683 vs 1684).
        incomplete = median_days >= 4 and last["active_days"] < median_days * 0.45
        if not incomplete and not level_mode and freq_zh == "月度":
            period_end = pd.Period(str(last["_period"]), freq="M").end_time
            incomplete = work["_dt"].max() < period_end - pd.Timedelta(days=2) and last["active_days"] < median_days * 0.9
        if panel_col and "entity_cnt" in trend_df.columns:
            incomplete = incomplete or last["entity_cnt"] < float(trend_df["entity_cnt"].max()) * 0.5
        if not incomplete:
            break
        curr_idx -= 1
    prev_idx = curr_idx - 1

    curr_period = str(trend_df.loc[curr_idx, "_period"])
    prev_period = str(trend_df.loc[prev_idx, "_period"])
    curr_total = float(trend_df.loc[curr_idx, "metric_sum"])
    prev_total = float(trend_df.loc[prev_idx, "metric_sum"])
    coverage_note_zh = coverage_note_en = ""
    if panel_col:
        _prev_e = set(work.loc[work["_period"] == prev_period, panel_col].dropna().astype(str))
        _curr_e = set(work.loc[work["_period"] == curr_period, panel_col].dropna().astype(str))
        _common = _prev_e & _curr_e
        if len(_common) >= 3:
            _mask = work[panel_col].astype(str).isin(_common)
            prev_total = float(work.loc[_mask & (work["_period"] == prev_period), "_val"].mean())
            curr_total = float(work.loc[_mask & (work["_period"] == curr_period), "_val"].mean())
            coverage_note_zh = f"面板数据同口径对比：仅比较两期共同覆盖的 {len(_common)} 个实体（基期 {len(_prev_e)}、当期 {len(_curr_e)}），指标取实体均值而非跨实体求和。"
            coverage_note_en = f"Like-for-like panel comparison over {len(_common)} entities present in both periods (baseline {len(_prev_e)}, current {len(_curr_e)}); metric is the entity mean, not a cross-entity sum."
        else:
            coverage_note_zh = "面板数据覆盖实体过少，均值对比仅供参考。"
            coverage_note_en = "Panel coverage is thin; mean comparison is indicative only."
    total_delta = curr_total - prev_total
    total_pct = (total_delta / prev_total * 100.0) if prev_total != 0 else 0.0
    # Percent change is meaningless when the baseline is near zero or the
    # sign flips (mean temperature crossing 0, snapshot cohorts): report
    # the absolute delta instead of a five-digit percentage.
    pct_meaningful = prev_total != 0 and (prev_total > 0) == (curr_total > 0) and abs(total_pct) <= 500
    pct_label = f"{total_pct:+.2f}%" if pct_meaningful else tr(lang, "基期接近零，百分比不具参考意义", "baseline near zero; % not meaningful")
    pct_title = f"{abs(total_pct):.2f}%" if pct_meaningful else tr(lang, f"{abs(total_delta):,.2f}（基期接近零）", f"{abs(total_delta):,.2f} (baseline near zero)")
    pct_inline = f" ({total_pct:+.2f}%)" if pct_meaningful else tr(lang, "（基期接近零，百分比不具参考意义）", " (baseline near zero; % not meaningful)")

    figures: dict[str, go.Figure] = {}

    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Bar(
            x=trend_df["_period"],
            y=trend_df["metric_sum"].round(2),
            name=tr(lang, f"{metric_col} {agg_zh}", f"{agg_en} {metric_col}"),
            marker_color="#3B82F6",
            opacity=0.82,
        )
    )
    if "unique_users" in trend_df.columns:
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["_period"],
                y=trend_df["unique_users"],
                name=tr(lang, "活跃用户数", "Active Users"),
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#F59E0B", width=3),
            )
        )
        fig_trend.update_layout(
            yaxis2=dict(
                title=tr(lang, "活跃用户数", "Active Users"),
                overlaying="y",
                side="right",
                showgrid=False,
            ),
        )

    fig_trend.update_layout(
        title=tr(lang, f"{freq_label}核心指标趋势监控 ({metric_col})", f"{freq_label} Metric Trend ({metric_col})"),
        xaxis=dict(title=tr(lang, f"{freq_label}周期", f"{freq_label} Period")),
        yaxis=dict(title=tr(lang, f"{metric_col} {agg_zh}", f"{agg_en} {metric_col}")),
        template=PLOTLY_TEMPLATE,
        height=400,
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=65, b=45, l=50, r=50),
    )
    figures["time_trend"] = fig_trend

    sub_df = work[work["_period"].isin([prev_period, curr_period])].copy()
    dim_tables: list[pd.DataFrame] = []
    best_dim: Optional[str] = None
    best_dim_df: Optional[pd.DataFrame] = None
    best_concentration = -1.0

    candidate_dims = [d for d in schema.dimensions if d in sub_df.columns and d != panel_col and sub_df[d].nunique(dropna=True) <= 50]
    if schema.item_id and schema.item_id in sub_df.columns and sub_df[schema.item_id].nunique() <= 30:
        candidate_dims.append(schema.item_id)

    c_dim = tr(lang, "拆解维度", "Dimension")
    c_seg = tr(lang, "维度值", "Segment")
    c_prev = tr(lang, "基期值", "Baseline")
    c_curr = tr(lang, "当期值", "Current")
    c_delta = tr(lang, "变化额(Delta)", "Delta")
    c_pct = tr(lang, "环比涨跌(%)", "PoP (%)")
    c_contrib = tr(lang, "异动贡献度(%)", "Contribution (%)")

    for dim in candidate_dims:
        tmp = sub_df.copy()
        tmp[dim] = tmp[dim].fillna(tr(lang, "未知/缺失", "Unknown")).astype(str)
        piv = tmp.pivot_table(index=dim, columns="_period", values="_val", aggfunc=agg_func, fill_value=0.0)
        for p in (prev_period, curr_period):
            if p not in piv.columns:
                piv[p] = 0.0
        piv = piv[[prev_period, curr_period]].reset_index()
        piv.columns = [c_seg, c_prev, c_curr]
        piv.insert(0, c_dim, dim)
        piv[c_delta] = (piv[c_curr] - piv[c_prev]).round(2)
        piv[c_pct] = np.where(
            piv[c_prev] > 0,
            ((piv[c_curr] - piv[c_prev]) / piv[c_prev] * 100.0).round(2),
            np.nan,
        )
        if abs(total_delta) > 1e-9:
            piv[c_contrib] = (piv[c_delta] / total_delta * 100.0).round(2)
        else:
            piv[c_contrib] = 0.0

        piv = piv.sort_values(c_contrib, ascending=False).reset_index(drop=True)
        dim_tables.append(piv)

        top_share = float(piv[c_contrib].iloc[0]) if not piv.empty else 0.0
        if top_share > best_concentration:
            best_concentration = top_share
            best_dim = dim
            best_dim_df = piv

    tables: dict[str, pd.DataFrame] = {
        tr(lang, f"{freq_label}趋势汇总表", f"{freq_label} Trend Summary"): trend_df.rename(
            columns={
                "_period": tr(lang, "周期", "Period"),
                "metric_sum": tr(lang, f"{metric_col}{agg_zh}", f"{agg_en} {metric_col}"),
                "record_cnt": tr(lang, "记录笔数", "Records"),
                "active_days": tr(lang, "覆盖天数", "Active Days"),
                "unique_users": tr(lang, "去重用户数", "Unique Users"),
            }
        )
    }

    insights: list[InsightCard] = []
    dir_zh = "上涨" if total_delta >= 0 else "下跌"
    dir_en = "increased" if total_delta >= 0 else "decreased"

    if best_dim and best_dim_df is not None and not best_dim_df.empty:
        all_attr_df = pd.concat(dim_tables, ignore_index=True)
        tables[
            tr(
                lang,
                f"异动多维贡献度拆解 ({prev_period} vs {curr_period})",
                f"Multi-Dimensional Attribution ({prev_period} vs {curr_period})",
            )
        ] = all_attr_df

        wf_rows = best_dim_df.sort_values(c_delta, ascending=(total_delta >= 0)).head(8)
        wf_x = [tr(lang, f"基期 ({prev_period})", f"Base ({prev_period})")] + wf_rows[c_seg].tolist()
        wf_y = [round(prev_total, 2)] + wf_rows[c_delta].tolist()
        wf_measure = ["absolute"] + ["relative"] * len(wf_rows)
        rem_delta = round(total_delta - float(wf_rows[c_delta].sum()), 2)
        if abs(rem_delta) > 0.01:
            wf_x.append(tr(lang, "其他项合计", "Others"))
            wf_y.append(rem_delta)
            wf_measure.append("relative")
        wf_x.append(tr(lang, f"当期 ({curr_period})", f"Current ({curr_period})"))
        wf_y.append(round(curr_total, 2))
        wf_measure.append("total")

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=wf_measure,
                x=wf_x,
                y=wf_y,
                text=[f"{v:+,.0f}" if m == "relative" else f"{v:,.0f}" for v, m in zip(wf_y, wf_measure)],
                textposition="outside",
                decreasing={"marker": {"color": "#EF4444"}},
                increasing={"marker": {"color": "#10B981"}},
                totals={"marker": {"color": "#2563EB"}},
            )
        )
        fig_wf.update_layout(
            title=tr(
                lang,
                f"核心指标异动拆解瀑布图：按【{best_dim}】归因 ({prev_period} → {curr_period})",
                f"Metric Change Waterfall by [{best_dim}] ({prev_period} → {curr_period})",
            ),
            yaxis=dict(title=metric_col),
            template=PLOTLY_TEMPLATE,
            height=420,
            margin=dict(t=60, b=50, l=50, r=30),
        )
        figures["attribution_waterfall"] = fig_wf

        driver_summaries: list[str] = []
        for d_tbl in dim_tables[:3]:
            d_name = str(d_tbl.loc[0, c_dim])
            d_val = str(d_tbl.loc[0, c_seg])
            d_delta = float(d_tbl.loc[0, c_delta])
            d_contrib = float(d_tbl.loc[0, c_contrib])
            driver_summaries.append(
                tr(
                    lang,
                    f"【{d_name}={d_val}】(变动 {d_delta:+,.2f}，贡献度 {d_contrib:.1f}%)",
                    f"[{d_name}={d_val}] (delta {d_delta:+,.2f}, contribution {d_contrib:.1f}%)",
                )
            )

        top_seg_val = best_dim_df.loc[0, c_seg]
        insights.append(
            InsightCard(
                module=tr(lang, "趋势与异动归因", "Trend & Attribution"),
                title=tr(
                    lang,
                    f"{curr_period} 核心指标环比{dir_zh} {pct_title}",
                    f"{curr_period} metric {dir_en} by {pct_title} PoP",
                ),
                severity="warning" if total_pct < -5.0 else ("success" if total_pct > 5.0 else "info"),
                finding=tr(
                    lang,
                    f"对比 {prev_period} ({prev_total:,.2f}) 与 {curr_period} ({curr_total:,.2f})，`{metric_col}` 净变动 {total_delta:+,.2f}{pct_inline}。" + coverage_note_zh,
                    f"Comparing {prev_period} ({prev_total:,.2f}) to {curr_period} ({curr_total:,.2f}), `{metric_col}` changed by {total_delta:+,.2f}{pct_inline}. " + coverage_note_en,
                ),
                root_cause=tr(
                    lang,
                    f"经多维贡献度拆解，主导本次{dir_zh}的核心驱动项依次为：" + "；".join(driver_summaries) + "。",
                    "Top multi-dimensional drivers explaining this shift: " + "; ".join(driver_summaries) + ".",
                ),
                action=tr(
                    lang,
                    f"建议针对第一驱动项【{best_dim}={top_seg_val}】做下钻交叉验证（拆解流量×转化率×客单价），"
                    + ("重点排查近期该细分渠道/区域的投放断流、库存缺货或价格策略调整。" if total_delta < 0 else "及时复盘该高增长细分盘的成功打法并评估资源追投空间。"),
                    f"Drill down into primary driver [{best_dim}={top_seg_val}] across traffic × conversion × unit value to "
                    + ("audit potential campaign drops, stockouts, or pricing friction." if total_delta < 0 else "replicate winning growth levers and evaluate scaling budget."),
                ),
            )
        )
    else:
        insights.append(
            InsightCard(
                module=tr(lang, "趋势监控", "Trend Monitoring"),
                title=tr(
                    lang,
                    f"{curr_period} 核心指标环比{dir_zh} {pct_title}",
                    f"{curr_period} metric {dir_en} by {pct_title} PoP",
                ),
                severity="warning" if total_pct < -5.0 else "info",
                finding=tr(
                    lang,
                    f"`{metric_col}` 从 {prev_period} 的 {prev_total:,.2f} 变动至 {curr_period} 的 {curr_total:,.2f} ({total_pct:+.2f}%)。" + coverage_note_zh,
                    f"`{metric_col}` moved from {prev_total:,.2f} ({prev_period}) to {curr_total:,.2f} ({curr_period}) {pct_inline}. " + coverage_note_en,
                ),
                root_cause=tr(
                    lang,
                    "当前数据集未检出可用分类拆解维度列。",
                    "No categorical breakdown dimensions detected in dataset.",
                ),
                action=tr(
                    lang,
                    "建议补充地区、渠道或商品品类维度字段以开启自动化异动归因瀑布图。",
                    "Add categorical columns (e.g., region, channel, category) to enable waterfall attribution.",
                ),
            )
        )

    # --- Anomaly detection (rolling median + MAD) ---
    # Native-frequency series: yearly/monthly panel data must not be
    # resampled to fake weeks (round-2: 42 datasets got pseudo week
    # dates and absurd deviations). Daily order data still aggregates
    # to weekly when the span allows, so a collapsing channel is named.
    _uniq_days = np.sort(work["_dt"].dt.normalize().unique())
    _gaps = np.diff(_uniq_days).astype("timedelta64[D]").astype(float) if len(_uniq_days) > 2 else np.array([1.0])
    _median_gap = float(np.median(_gaps)) if len(_gaps) else 1.0
    if _median_gap >= 300:
        anom_freq, anom_label_zh, anom_label_en = "Y", "年度", "Yearly"
        work["_anom_period"] = work["_dt"].dt.strftime("%Y")
    elif _median_gap >= 25:
        anom_freq, anom_label_zh, anom_label_en = "M", "月度", "Monthly"
        work["_anom_period"] = work["_dt"].dt.to_period("M").astype(str)
    elif _median_gap >= 6:
        anom_freq, anom_label_zh, anom_label_en = "W", "周度", "Weekly"
        work["_anom_period"] = work["_dt"].dt.to_period("W").apply(lambda p: str(p.start_time.date()))
    elif span_days >= 56:
        anom_freq, anom_label_zh, anom_label_en = "W", "周度", "Weekly"
        work["_anom_period"] = work["_dt"].dt.to_period("W").apply(lambda p: str(p.start_time.date()))
    elif span_days >= 14:
        anom_freq, anom_label_zh, anom_label_en = "D", "日度", "Daily"
        work["_anom_period"] = work["_dt"].dt.strftime("%Y-%m-%d")
    else:
        anom_freq = None
    if anom_freq:
        periods = sorted(work["_anom_period"].unique())
        if len(periods) >= 9 and anom_freq in ("W", "D"):
            last_days = work[work["_anom_period"] == periods[-1]]["_day"].nunique()
            typical = work.groupby("_anom_period")["_day"].nunique().median()
            if last_days < max(2.0, typical * 0.45):
                periods = periods[:-1]
        anom_rows: list[dict] = []
        # Mean-mode series: missing periods stay missing (no zero fill);
        # sum-mode daily/weekly: zero-fill is a real zero.
        _fill = 0.0 if agg_func == "sum" else np.nan
        overall = work.groupby("_anom_period")["_val"].agg(agg_func).reindex(periods)
        if agg_func == "sum":
            overall = overall.fillna(0.0)
        else:
            overall = overall.dropna()
        for a in detect_anomalies(overall):
            anom_rows.append({**a, "scope": tr(lang, "大盘整体", "Overall")})
        for dim in candidate_dims[:3]:
            seg_vals = work[dim].dropna().astype(str).value_counts().head(12).index.tolist()
            for seg in seg_vals:
                seg_series = (
                    work[work[dim].astype(str) == seg]
                    .groupby("_anom_period")["_val"].agg(agg_func)
                    .reindex(periods)
                )
                if agg_func == "sum":
                    seg_series = seg_series.fillna(0.0)
                else:
                    seg_series = seg_series.dropna()
                if seg_series.abs().sum(skipna=True) == 0:
                    continue
                for a in detect_anomalies(seg_series):
                    anom_rows.append({**a, "scope": f"{dim}={seg}"})
        if anom_rows:
            anom_rows.sort(key=lambda r: -abs(r["z"]))
            top = anom_rows[0]
            tables[tr(lang, f"{anom_label_zh}异常点检测表", f"{anom_label_en} Anomaly Detection")] = pd.DataFrame(
                [
                    {
                        tr(lang, "范围", "Scope"): r["scope"],
                        tr(lang, "周期", "Period"): r["period"],
                        tr(lang, "实际值", "Actual"): r["actual"],
                        tr(lang, "期望值(滚动中位数)", "Expected (Rolling Median)"): r["expected"],
                        tr(lang, "偏离幅度(%)", "Deviation (%)"): r["deviation_pct"],
                        tr(lang, "稳健Z值", "Robust Z"): r["z"],
                    }
                    for r in anom_rows[:20]
                ]
            )
            insights.append(
                InsightCard(
                    module=tr(lang, "异常检测", "Anomaly Detection"),
                    title=tr(
                        lang,
                        f"检出 {len(anom_rows)} 个{anom_label_zh}异常点，最显著：{top['scope']} 于 {top['period']} 偏离 {top['deviation_pct']:+.1f}%",
                        f"{len(anom_rows)} {anom_label_en.lower()} anomalies detected; strongest: {top['scope']} at {top['period']} ({top['deviation_pct']:+.1f}%)",
                    ),
                    severity="warning" if top["deviation_pct"] < 0 else "info",
                    finding=tr(
                        lang,
                        f"滚动中位数+MAD 稳健检测（|Z|≥3.5 且偏离≥25%）：{top['scope']} 在 {top['period']} 实际 {top['actual']:,.2f}，期望 {top['expected']:,.2f}，偏离 {top['deviation_pct']:+.1f}%（Z={top['z']:.2f}）。完整清单见异常点检测表。",
                        f"Rolling-median + MAD detection (|Z|>=3.5 and deviation>=25%): {top['scope']} at {top['period']} was {top['actual']:,.2f} vs expected {top['expected']:,.2f} ({top['deviation_pct']:+.1f}%, Z={top['z']:.2f}). See the anomaly table for the full list.",
                    ),
                    root_cause=tr(
                        lang,
                        "异常点是统计偏离信号，不等于因果结论；需结合投放、库存、价格与活动日历核实。",
                        "An anomaly is a statistical deviation signal, not a causal finding; verify against campaigns, inventory, pricing, and the activity calendar.",
                    ),
                    action=tr(
                        lang,
                        f"优先核查 {top['scope']} 在 {top['period']} 前后的运营动作与数据采集是否正常。",
                        f"First audit operations and data collection for {top['scope']} around {top['period']}.",
                    ),
                )
            )

    # Snapshot caution: publish/creation time is not observation time.
    if re.search(r"(publish|created|release|发行|发布时间|创建时间|上架)", ts_col, flags=re.IGNORECASE):
        insights.append(
            InsightCard(
                module=tr(lang, "趋势与异动归因", "Trend & Attribution"),
                title=tr(lang, "时间轴为发布时间，趋势结论需谨慎", "Timestamp is publish time; read trends with caution"),
                severity="info",
                finding=tr(
                    lang,
                    f"时间字段 `{ts_col}` 是内容发布时间而非观测/上榜时间，榜单快照类数据的周期对比反映的是不同年代作品的构成差异，不代表指标随时间的变化。",
                    f"`{ts_col}` is content publish time, not observation time; period comparisons on chart snapshots reflect cohort composition, not metric movement over time.",
                ),
                root_cause=tr(lang, "快照数据缺少多次观测时间。", "Snapshot data lacks repeated observation timestamps."),
                action=tr(lang, "如需趋势结论，请提供多期快照或真实观测时间字段。", "Provide multi-period snapshots or a true observation timestamp for trend claims."),
            )
        )

    return AnalysisSection(
        key="attribution",
        title=tr(lang, "📉 时间趋势监控与指标异动归因", "📉 Time-Series Trend & Attribution"),
        description=tr(
            lang,
            f"自动按{freq_label}聚合核心指标趋势，并对最新完整周期 ({prev_period} → {curr_period}) 执行多维异动贡献率拆解。",
            f"{freq_label} metric tracking and multi-dimensional contribution waterfall ({prev_period} → {curr_period}).",
        ),
        summary_kpis={
            tr(lang, "聚合粒度", "Granularity"): freq_label,
            tr(lang, f"基期{agg_zh}", f"Baseline {agg_en}"): f"{prev_total:,.2f}",
            tr(lang, f"当期{agg_zh}", f"Current {agg_en}"): f"{curr_total:,.2f}",
            tr(lang, "聚合口径", "Aggregation"): tr(lang, "均值（水平/比率类指标）" if level_mode else "求和", "Mean (level/rate metric)" if level_mode else "Sum"),
            tr(lang, "当期环比变动", "PoP Change"): pct_label,
            tr(lang, "首要归因维度", "Top Driver Dim"): best_dim or tr(lang, "无可用维度", "N/A"),
        },
        tables=tables,
        figures=figures,
        insights=insights,
    )
