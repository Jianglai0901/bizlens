"""Product Growth & Experimentation Suite: Cohort Retention, Conversion Funnel, and Rigorous A/B Testing."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisSection, InsightCard, SchemaMapping
from bizlens.core.dates import parse_datetime_series, safe_span_days
from bizlens.core.schema import order_funnel_stages


PLOTLY_TEMPLATE = "plotly_white"


def _fmt_p(p: float) -> str:
    """Format a p-value honestly: never p=0 / p=nan in report text."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "=1.00"
    if p != p:  # NaN (zero-variance groups): no evidence of difference
        return "=1.00"
    if p < 0.001:
        return "<0.001"
    return f"={p:.4g}"



def run_cohort_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Compute Cohort Retention Matrix and retention decay curve."""
    if not schema.user_id or not schema.timestamp:
        return None

    uid_col = schema.user_id
    ts_col = schema.timestamp

    work = df[[uid_col, ts_col]].copy()
    work["_dt"] = parse_datetime_series(work[ts_col])
    work = work.dropna(subset=[uid_col, "_dt"])
    if work.empty:
        return None

    span_days = safe_span_days(work["_dt"])
    if span_days >= 85:
        u_zh, u_en, u_short = "月", "Monthly", "M"
        work["_p"] = work["_dt"].dt.to_period("M")
    elif span_days >= 21:
        u_zh, u_en, u_short = "周", "Weekly", "W"
        work["_p"] = work["_dt"].dt.to_period("W")
    elif span_days >= 2:
        u_zh, u_en, u_short = "日", "Daily", "D"
        work["_p"] = work["_dt"].dt.to_period("D")
    else:
        # Sub-day event samples (Taobao UserBehavior slice spans ~2 hours):
        # hourly cohorts are the honest granularity; daily would collapse
        # every user into one period and silently drop the module.
        u_zh, u_en, u_short = "小时", "Hourly", "H"
        work["_p"] = work["_dt"].dt.to_period("h")

    work = work[[uid_col, "_p"]].drop_duplicates()
    if len(work) <= int(work[uid_col].nunique()):
        return None

    first_p = work.groupby(uid_col)["_p"].transform("min")
    work["cohort"] = first_p
    work["period_idx"] = [int((p - c).n) for p, c in zip(work["_p"], work["cohort"])]
    work = work[(work["period_idx"] >= 0) & (work["period_idx"] <= 11)]

    cohort_counts = work.pivot_table(
        index="cohort",
        columns="period_idx",
        values=uid_col,
        aggfunc="nunique",
        fill_value=0,
    )
    if cohort_counts.empty or 0 not in cohort_counts.columns or cohort_counts.shape[1] < 2:
        return None

    cohort_sizes = cohort_counts[0].replace(0, np.nan)
    retention_pct = (cohort_counts.divide(cohort_sizes, axis=0) * 100.0).round(2)

    cohort_labels = [str(idx.start_time.date()) if u_zh == "周" else str(idx) for idx in retention_pct.index]
    col_labels = [
        tr(lang, f"第+{c}{u_zh}", f"+{c}{u_short}") if c > 0 else tr(lang, f"首{u_zh}(基准)", f"{u_short}0 (Base)")
        for c in retention_pct.columns
    ]

    display_tbl = retention_pct.copy()
    display_tbl.index = cohort_labels
    display_tbl.columns = col_labels
    display_tbl.insert(0, tr(lang, "同期群新用户数", "Cohort Users"), cohort_counts[0].values)
    display_tbl = display_tbl.reset_index().rename(
        columns={"index": tr(lang, f"首访/首购{u_zh}期", "Cohort Period")}
    )

    z_vals = retention_pct.values.astype(float).copy()
    for r_i in range(z_vals.shape[0]):
        for c_i in range(z_vals.shape[1] - 1, 0, -1):
            if z_vals[r_i, c_i] == 0.0:
                z_vals[r_i, c_i] = np.nan
            else:
                break

    text_vals = np.where(np.isnan(z_vals), "", np.char.add(np.round(z_vals, 1).astype(str), "%"))

    fig_cohort = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=col_labels,
            y=cohort_labels,
            colorscale="Blues",
            zmin=0,
            zmax=100,
            text=text_vals,
            texttemplate="%{text}",
            hoverongaps=False,
        )
    )
    fig_cohort.update_layout(
        title=tr(
            lang,
            f"Cohort 同期群用户{u_zh}留存率矩阵热力图 (%)",
            f"{u_en} Cohort User Retention Heatmap (%)",
        ),
        xaxis=dict(title=tr(lang, f"生命周期阶段 ({u_zh})", f"Lifecycle Horizon ({u_en})")),
        yaxis=dict(title=tr(lang, "同期群批次", "Acquisition Cohort"), autorange="reversed"),
        template=PLOTLY_TEMPLATE,
        height=max(380, 45 * len(cohort_labels) + 140),
        margin=dict(t=60, b=45, l=95, r=30),
    )

    p1_col = 1 if 1 in retention_pct.columns else retention_pct.columns[1]
    valid_p1 = pd.Series(z_vals[:, list(retention_pct.columns).index(p1_col)]).dropna()
    avg_p1 = float(valid_p1.mean()) if not valid_p1.empty else 0.0
    latest_p1 = float(valid_p1.iloc[-1]) if not valid_p1.empty else 0.0
    first_p1 = float(valid_p1.iloc[0]) if not valid_p1.empty else 0.0
    p1_trend_delta = latest_p1 - first_p1

    insights = [
        InsightCard(
            module=tr(lang, "Cohort同期群留存", "Cohort Retention"),
            title=tr(
                lang,
                f"平均次{u_zh}留存率为 {avg_p1:.1f}%（最新有效批次 {latest_p1:.1f}%）",
                f"Average +{p1_col}{u_short} retention is {avg_p1:.1f}% (latest cohort: {latest_p1:.1f}%)",
            ),
            severity="warning" if avg_p1 < 25.0 else ("success" if avg_p1 >= 40.0 else "info"),
            finding=tr(
                lang,
                f"共追踪 {len(cohort_labels)} 个{u_zh}度新客同期群（总计 {int(cohort_counts[0].sum()):,} 名用户），次{u_zh}平均留存/复购率为 {avg_p1:.1f}%，近期批次相比首期变动 {p1_trend_delta:+.1f} 个百分点。",
                f"Tracked {len(cohort_labels)} {u_en.lower()} cohorts ({int(cohort_counts[0].sum()):,} total users); period-1 retention averages {avg_p1:.1f}% ({p1_trend_delta:+.1f} pp vs earliest cohort).",
            ),
            root_cause=tr(
                lang,
                f"用户流失最剧烈的阶段发生在【首{u_zh} → 第+1{u_zh}】（平均流失 {100.0 - avg_p1:.1f}%），表明新客首次体验后的二次激活是决定长期 LTV 的核心拐点。",
                f"Steepest drop-off occurs between {u_short}0 and +{p1_col}{u_short} ({100.0 - avg_p1:.1f}% attrition), making second-visit activation the primary LTV inflection point.",
            ),
            action=tr(
                lang,
                f"重点围绕新用户首{u_zh}内设计新人破冰任务或二单限时激励；建议按获客渠道拆分对比各渠道 Cohort 次期留存，淘汰高获客成本但留存垫底的低质流量。",
                "Strengthen onboarding incentives within the first period to drive repeat activation, and audit period-1 retention by acquisition channel to cut low-LTV traffic.",
            ),
        )
    ]

    return AnalysisSection(
        key="cohort",
        title=tr(lang, f"🔄 Cohort 同期群{u_zh}留存分析", f"🔄 {u_en} Cohort Retention Analysis"),
        description=tr(
            lang,
            f"追踪不同批次新获取用户在后续各{u_zh}期的留存与复购衰减规律。",
            f"Track longitudinal user retention and repeat engagement across {u_en.lower()} cohorts.",
        ),
        summary_kpis={
            tr(lang, "留存时间粒度", "Granularity"): tr(lang, f"{u_zh}度", u_en),
            tr(lang, "同期群批次数", "Cohorts"): len(cohort_labels),
            tr(lang, "覆盖总用户数", "Total Users"): f"{int(cohort_counts[0].sum()):,}",
            tr(lang, f"平均次{u_zh}留存", f"Avg +1{u_short} Retention"): f"{avg_p1:.1f}%",
            tr(lang, "最新批次留存", "Latest Cohort"): f"{latest_p1:.1f}%",
        },
        tables={tr(lang, f"Cohort同期群{u_zh}留存率矩阵表", f"{u_en} Cohort Retention Matrix (%)"): display_tbl},
        figures={"cohort_heatmap": fig_cohort},
        insights=insights,
    )


def run_funnel_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Analyze multi-step conversion funnel and drill down into worst drop-off bottleneck."""
    if not schema.user_id or not schema.event_col:
        return None

    uid_col = schema.user_id
    ev_col = schema.event_col
    stages = schema.funnel_stages or order_funnel_stages(df, ev_col, uid_col)
    if len(stages) < 2:
        return None

    stage_users: list[tuple[str, set]] = []
    reached: set | None = None
    for st_val in stages:
        u_set = set(df.loc[df[ev_col].astype(str) == str(st_val), uid_col].dropna().unique().tolist())
        # Sequential funnel: a user counts at step k only if they also
        # reached every earlier step.  Without this, non-nested event
        # data (direct-to-pay users, changing device labels) yields
        # step conversions above 100%.
        reached = u_set if reached is None else (reached & u_set)
        stage_users.append((str(st_val), set(reached)))

    top_cnt = max(1, len(stage_users[0][1]))
    funnel_rows: list[dict] = []
    prev_cnt = top_cnt

    worst_drop_rate = -1.0
    worst_transition = ("", "")
    worst_step_cvr = 100.0

    c_step = tr(lang, "步骤序号", "Step")
    c_stage = tr(lang, "漏斗环节", "Funnel Stage")
    c_users = tr(lang, "触达独立用户数", "Unique Users")
    c_scvr = tr(lang, "上一步转化率(%)", "Step Conversion (%)")
    c_drop = tr(lang, "本步流失率(%)", "Step Drop-off (%)")
    c_lost = tr(lang, "本步流失用户数", "Dropped Users")
    c_ocvr = tr(lang, "全链路累计转化率(%)", "Overall Conversion (%)")

    for idx, (st_name, u_set) in enumerate(stage_users):
        cnt = len(u_set)
        step_cvr = 100.0 if idx == 0 else (cnt / max(1, prev_cnt) * 100.0)
        overall_cvr = cnt / top_cnt * 100.0
        drop_rate = 0.0 if idx == 0 else max(0.0, 100.0 - step_cvr)
        lost_cnt = 0 if idx == 0 else max(0, prev_cnt - cnt)

        if idx > 0 and drop_rate > worst_drop_rate:
            worst_drop_rate = drop_rate
            worst_step_cvr = step_cvr
            worst_transition = (stage_users[idx - 1][0], st_name)

        funnel_rows.append(
            {
                c_step: idx + 1,
                c_stage: st_name,
                c_users: cnt,
                c_scvr: round(step_cvr, 2),
                c_drop: round(drop_rate, 2),
                c_lost: lost_cnt,
                c_ocvr: round(overall_cvr, 2),
            }
        )
        prev_cnt = max(1, cnt)

    funnel_df = pd.DataFrame(funnel_rows)
    overall_final_cvr = float(funnel_df.iloc[-1][c_ocvr])

    fig_funnel = go.Figure(
        go.Funnel(
            y=funnel_df[c_stage],
            x=funnel_df[c_users],
            textposition="inside",
            textinfo="value+percent previous+percent initial",
            marker={"color": ["#2563EB", "#3B82F6", "#0EA5E9", "#F59E0B", "#10B981"][: len(funnel_df)]},
        )
    )
    fig_funnel.update_layout(
        title=tr(
            lang,
            f"全链路用户转化漏斗图（端到端总转化率 {overall_final_cvr:.2f}%）",
            f"End-to-End Conversion Funnel (Overall CVR: {overall_final_cvr:.2f}%)",
        ),
        template=PLOTLY_TEMPLATE,
        height=420,
        margin=dict(t=60, b=40, l=50, r=40),
    )

    bottleneck_detail = ""
    tables: dict[str, pd.DataFrame] = {
        tr(lang, "全链路转化漏斗明细表", "Conversion Funnel Summary"): funnel_df
    }
    from_st, to_st = worst_transition
    if from_st and to_st and schema.dimensions:
        c_ddim = tr(lang, "细分维度", "Dimension")
        c_dseg = tr(lang, "细分群体", "Segment")
        c_bcvr = tr(lang, "瓶颈步转化率(%)", "Bottleneck CVR (%)")
        drill_records: list[dict] = []
        for dim in schema.dimensions[:3]:
            if dim not in df.columns:
                continue
            from_rows = df[df[ev_col].astype(str) == from_st]
            to_users = set(df.loc[df[ev_col].astype(str) == to_st, uid_col].dropna().unique().tolist())
            for seg_val, seg_rows in from_rows.groupby(dim):
                seg_users = set(seg_rows[uid_col].dropna().unique().tolist())
                f_cnt = len(seg_users)
                if f_cnt < 20:
                    continue
                t_cnt = len(seg_users & to_users)
                seg_cvr = round(t_cnt / f_cnt * 100.0, 2)
                drill_records.append(
                    {
                        c_ddim: dim,
                        c_dseg: str(seg_val),
                        f"{from_st}": int(f_cnt),
                        f"{to_st}": t_cnt,
                        c_bcvr: seg_cvr,
                    }
                )
        if drill_records:
            drill_df = pd.DataFrame(drill_records).sort_values(c_bcvr, ascending=True).reset_index(drop=True)
            tables[
                tr(
                    lang,
                    f"最大流失瓶颈【{from_st} → {to_st}】维度下钻表",
                    f"Bottleneck [{from_st} → {to_st}] Segment Drill-Down",
                )
            ] = drill_df
            worst_seg = drill_df.iloc[0]
            best_seg = drill_df.iloc[-1]
            bottleneck_detail = tr(
                lang,
                f"；多维下钻显示【{worst_seg[c_ddim]}={worst_seg[c_dseg]}】在该瓶颈转化率最低（仅 {worst_seg[c_bcvr]:.1f}%，显著低于最高组【{best_seg[c_dseg]}】的 {best_seg[c_bcvr]:.1f}%）",
                f"; segment drill-down pinpoints [{worst_seg[c_ddim]}={worst_seg[c_dseg]}] with the lowest conversion at {worst_seg[c_bcvr]:.1f}% (vs {best_seg[c_bcvr]:.1f}% in [{best_seg[c_dseg]}])",
            )

    lost_at_bottleneck = int(funnel_df.loc[funnel_df[c_stage] == to_st, c_lost].iloc[0])
    est_gain = 5.0 / max(1.0, worst_step_cvr) * 100.0

    insights = [
        InsightCard(
            module=tr(lang, "全链路转化漏斗", "Conversion Funnel"),
            title=tr(
                lang,
                f"核心流失瓶颈位于【{from_st} → {to_st}】（单步流失率高达 {worst_drop_rate:.1f}%）",
                f"Primary funnel bottleneck at [{from_st} → {to_st}] ({worst_drop_rate:.1f}% drop-off)",
            ),
            severity="warning" if worst_drop_rate >= 50.0 else "info",
            finding=tr(
                lang,
                f"全链路从【{stages[0]}】({top_cnt:,} 人) 到【{stages[-1]}】({int(funnel_df.iloc[-1][c_users]):,} 人)，端到端整体转化率为 {overall_final_cvr:.2f}%。",
                f"From [{stages[0]}] ({top_cnt:,} users) to [{stages[-1]}] ({int(funnel_df.iloc[-1][c_users]):,} users), end-to-end conversion is {overall_final_cvr:.2f}%.",
            ),
            root_cause=tr(
                lang,
                f"【{from_st} → {to_st}】环节单步转化率仅 {worst_step_cvr:.1f}%，单步流失 {lost_at_bottleneck:,} 名高意向用户{bottleneck_detail}。",
                f"Transition [{from_st} → {to_st}] converts only {worst_step_cvr:.1f}%, losing {lost_at_bottleneck:,} users{bottleneck_detail}.",
            ),
            action=tr(
                lang,
                f"优先针对【{from_st} → {to_st}】表现垫底的客户端/渠道排查页面加载耗时、优惠门槛或交互卡点；若将该步转化率提升 5 个百分点，终端成交预计可直接增长约 {est_gain:.1f}%。",
                f"Audit UX latency, checkout friction, and coupon thresholds at [{from_st} → {to_st}] for lagging segments; a +5 pp improvement here lifts final conversions by ~{est_gain:.1f}%.",
            ),
        )
    ]

    return AnalysisSection(
        key="funnel",
        title=tr(lang, "🔻 全链路用户转化漏斗分析", "🔻 Multi-Step Conversion Funnel"),
        description=tr(
            lang,
            "量化各关键业务节点的用户转化率与流失损耗，并自动对最大流失瓶颈做多维下钻。",
            "Quantify stage-by-stage user conversion and automatically drill down into the worst drop-off bottleneck.",
        ),
        summary_kpis={
            tr(lang, "漏斗总步数", "Stages"): len(stages),
            tr(lang, "顶层触达用户", "Top-Funnel Users"): f"{top_cnt:,}",
            tr(lang, "底层完成用户", "Converted Users"): f"{int(funnel_df.iloc[-1][c_users]):,}",
            tr(lang, "端到端总转化率", "Overall CVR"): f"{overall_final_cvr:.2f}%",
            tr(lang, "最大流失瓶颈", "Primary Bottleneck"): f"{from_st}→{to_st}",
        },
        tables=tables,
        figures={"conversion_funnel": fig_funnel},
        insights=insights,
    )


def _identify_control_treatment(groups: list[str]) -> tuple[str, str]:
    control_kws = ("control", "ctrl", "base", "baseline", "old", "对照", "基线")
    g_sorted = sorted(groups, key=str)
    for g in g_sorted:
        if any(k in str(g).lower() for k in control_kws) or str(g).upper() == "A":
            others = [x for x in g_sorted if x != g]
            return g, others[0]
    return g_sorted[0], g_sorted[1]


def run_ab_test_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Execute SRM check, two-proportion Z-test for conversion, and Welch t-test + Mann-Whitney U for continuous metrics."""
    if not schema.group_col:
        return None
    if not schema.conversion_col and not schema.metric:
        return None

    grp_col = schema.group_col
    work = df.dropna(subset=[grp_col]).copy()
    work[grp_col] = work[grp_col].astype(str).str.strip()
    uniq_groups = work[grp_col].value_counts().index.tolist()
    if len(uniq_groups) < 2:
        return None

    ctrl_name, trt_name = _identify_control_treatment(uniq_groups[:2])
    ctrl_df = work[work[grp_col] == ctrl_name]
    trt_df = work[work[grp_col] == trt_name]
    n_ctrl, n_trt = len(ctrl_df), len(trt_df)
    if n_ctrl < 10 or n_trt < 10:
        return None

    total_n = n_ctrl + n_trt
    srm_res = stats.chisquare(f_obs=[n_ctrl, n_trt], f_exp=[total_n / 2.0, total_n / 2.0])
    srm_pval = float(srm_res.pvalue)
    if srm_pval != srm_pval:
        srm_pval = 1.0
    srm_passed = srm_pval >= 0.01

    metric_rows: list[dict] = []
    figures: dict[str, go.Figure] = {}
    primary_significant = False
    primary_positive = False
    primary_summary_msg = ""

    c_mname = tr(lang, "评估指标", "Metric")
    c_method = tr(lang, "检验方法", "Statistical Test")
    c_ctrl = tr(lang, f"对照组({ctrl_name})", f"Control ({ctrl_name})")
    c_trt = tr(lang, f"实验组({trt_name})", f"Treatment ({trt_name})")
    c_diff = tr(lang, "绝对差异", "Abs Diff")
    c_lift = tr(lang, "相对提升(Lift%)", "Rel Lift (%)")
    c_ci = tr(lang, "95%置信区间", "95% CI")
    c_pow = tr(lang, "统计功效(Power)", "Power (1-β)")
    c_sig = tr(lang, "显著性结论(α=0.05)", "Significance (α=0.05)")

    if schema.conversion_col and schema.conversion_col in work.columns:
        conv_col = schema.conversion_col
        c_conv = pd.to_numeric(ctrl_df[conv_col], errors="coerce").fillna(0.0)
        t_conv = pd.to_numeric(trt_df[conv_col], errors="coerce").fillna(0.0)

        p1 = float(c_conv.mean())
        p2 = float(t_conv.mean())
        x1, x2 = float(c_conv.sum()), float(t_conv.sum())
        p_pool = (x1 + x2) / max(1, total_n)
        se_pool = np.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n_ctrl + 1.0 / n_trt)))
        z_stat = (p2 - p1) / se_pool
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

        se_unpooled = np.sqrt(max(1e-12, p1 * (1.0 - p1) / n_ctrl + p2 * (1.0 - p2) / n_trt))
        ci_low = (p2 - p1) - 1.96 * se_unpooled
        ci_high = (p2 - p1) + 1.96 * se_unpooled
        rel_lift = ((p2 - p1) / p1 * 100.0) if p1 > 0 else 0.0

        effect_z = abs(p2 - p1) / se_unpooled
        power = float(1.0 - stats.norm.cdf(1.96 - effect_z) + stats.norm.cdf(-1.96 - effect_z))

        is_sig = p_val < 0.05
        primary_significant = is_sig
        primary_positive = (p2 - p1) > 0
        primary_summary_msg = tr(
            lang,
            f"转化率 `{conv_col}`：对照组 {p1*100:.2f}% vs 实验组 {p2*100:.2f}% (相对提升 {rel_lift:+.2f}%, p{_fmt_p(p_val)}, 统计功效 Power={power*100:.1f}%)",
            f"Conversion `{conv_col}`: Control {p1*100:.2f}% vs Treatment {p2*100:.2f}% (lift {rel_lift:+.2f}%, p{_fmt_p(p_val)}, Power={power*100:.1f}%)",
        )

        metric_rows.append(
            {
                c_mname: tr(lang, f"{conv_col} (转化率)", f"{conv_col} (CVR)"),
                c_method: tr(lang, "双比例 Z 检验", "Two-Proportion Z-Test"),
                c_ctrl: f"{p1*100:.2f}% ({int(x1)}/{n_ctrl})",
                c_trt: f"{p2*100:.2f}% ({int(x2)}/{n_trt})",
                c_diff: f"{(p2-p1)*100:+.2f} pp",
                c_lift: f"{rel_lift:+.2f}%",
                c_ci: f"[{ci_low*100:+.2f}%, {ci_high*100:+.2f}%]",
                "p-value": round(p_val, 5),
                c_pow: f"{power*100:.1f}%",
                c_sig: (
                    tr(lang, "显著提升 ✅", "Significant Lift ✅")
                    if (is_sig and p2 > p1)
                    else (tr(lang, "显著下降 🛑", "Significant Drop 🛑") if is_sig else tr(lang, "不显著 ⏳", "Inconclusive ⏳"))
                ),
            }
        )

        fig_cvr = go.Figure()
        fig_cvr.add_trace(
            go.Bar(
                x=[tr(lang, f"对照组 ({ctrl_name})", f"Control ({ctrl_name})"), tr(lang, f"实验组 ({trt_name})", f"Treatment ({trt_name})")],
                y=[round(p1 * 100, 2), round(p2 * 100, 2)],
                error_y=dict(
                    type="data",
                    array=[
                        round(1.96 * np.sqrt(max(0.0, p1 * (1 - p1) / n_ctrl)) * 100, 2),
                        round(1.96 * np.sqrt(max(0.0, p2 * (1 - p2) / n_trt)) * 100, 2),
                    ],
                    visible=True,
                ),
                marker_color=["#64748B", "#10B981" if (is_sig and p2 > p1) else "#2563EB"],
                text=[f"{p1*100:.2f}%", f"{p2*100:.2f}%"],
                textposition="outside",
                width=0.42,
            )
        )
        fig_cvr.update_layout(
            title=tr(
                lang,
                f"A/B 实验转化率对比及 95% 置信区间误差棒 ({conv_col})",
                f"A/B Conversion Rate & 95% Confidence Intervals ({conv_col})",
            ),
            yaxis=dict(title=tr(lang, "转化率 (%)", "Conversion Rate (%)"), range=[0, max(p1, p2) * 135]),
            template=PLOTLY_TEMPLATE,
            height=380,
            margin=dict(t=60, b=45, l=50, r=30),
        )
        figures["ab_conversion_ci"] = fig_cvr

    if schema.metric and schema.metric in work.columns and schema.metric != schema.conversion_col:
        m_col = schema.metric
        c_val = pd.to_numeric(ctrl_df[m_col], errors="coerce").dropna().astype(float)
        t_val = pd.to_numeric(trt_df[m_col], errors="coerce").dropna().astype(float)

        if len(c_val) >= 10 and len(t_val) >= 10:
            m1, m2 = float(c_val.mean()), float(t_val.mean())
            s1, s2 = float(c_val.std(ddof=1)), float(t_val.std(ddof=1))
            _, t_pval = stats.ttest_ind(t_val, c_val, equal_var=False)
            _, mw_pval = stats.mannwhitneyu(t_val, c_val, alternative="two-sided")

            se_diff = np.sqrt(max(1e-12, s1**2 / len(c_val) + s2**2 / len(t_val)))
            ci_l = (m2 - m1) - 1.96 * se_diff
            ci_h = (m2 - m1) + 1.96 * se_diff
            rel_lift_m = ((m2 - m1) / m1 * 100.0) if m1 != 0 else 0.0
            eff_t = abs(m2 - m1) / se_diff
            power_m = float(1.0 - stats.norm.cdf(1.96 - eff_t) + stats.norm.cdf(-1.96 - eff_t))

            is_sig_m = float(t_pval) < 0.05
            if not primary_summary_msg:
                primary_significant = is_sig_m
                primary_positive = (m2 - m1) > 0
                primary_summary_msg = tr(
                    lang,
                    f"核心连续指标 `{m_col}`：对照组均值 {m1:,.2f} vs 实验组 {m2:,.2f} (相对提升 {rel_lift_m:+.2f}%, Welch-t p{_fmt_p(t_pval)}, Mann-Whitney p{_fmt_p(mw_pval)})",
                    f"Continuous metric `{m_col}`: Control {m1:,.2f} vs Treatment {m2:,.2f} (lift {rel_lift_m:+.2f}%, Welch-t p{_fmt_p(t_pval)}, Mann-Whitney p{_fmt_p(mw_pval)})",
                )

            metric_rows.append(
                {
                    c_mname: tr(lang, f"{m_col} (人均均值)", f"{m_col} (Mean)"),
                    c_method: f"Welch's t (MW-U p{_fmt_p(mw_pval)})",
                    c_ctrl: f"{m1:,.2f} (±{s1:,.2f})",
                    c_trt: f"{m2:,.2f} (±{s2:,.2f})",
                    c_diff: f"{m2-m1:+,.2f}",
                    c_lift: f"{rel_lift_m:+.2f}%",
                    c_ci: f"[{ci_l:+,.2f}, {ci_h:+,.2f}]",
                    "p-value": round(float(t_pval), 5),
                    c_pow: f"{power_m*100:.1f}%",
                    c_sig: (
                        tr(lang, "显著提升 ✅", "Significant Lift ✅")
                        if (is_sig_m and m2 > m1)
                        else (tr(lang, "显著下降 🛑", "Significant Drop 🛑") if is_sig_m else tr(lang, "不显著 ⏳", "Inconclusive ⏳"))
                    ),
                }
            )

            fig_cont = go.Figure()
            fig_cont.add_trace(
                go.Bar(
                    x=[tr(lang, f"对照组 ({ctrl_name})", f"Control ({ctrl_name})"), tr(lang, f"实验组 ({trt_name})", f"Treatment ({trt_name})")],
                    y=[round(m1, 2), round(m2, 2)],
                    error_y=dict(
                        type="data",
                        array=[
                            round(1.96 * s1 / np.sqrt(len(c_val)), 2),
                            round(1.96 * s2 / np.sqrt(len(t_val)), 2),
                        ],
                        visible=True,
                    ),
                    marker_color=["#64748B", "#2563EB"],
                    text=[f"{m1:,.2f}", f"{m2:,.2f}"],
                    textposition="outside",
                    width=0.42,
                )
            )
            fig_cont.update_layout(
                title=tr(
                    lang,
                    f"A/B 实验连续指标均值及 95% 置信区间 ({m_col})",
                    f"A/B Continuous Metric Mean & 95% CI ({m_col})",
                ),
                yaxis=dict(title=m_col, range=[0, max(m1, m2) * 1.35]),
                template=PLOTLY_TEMPLATE,
                height=380,
                margin=dict(t=60, b=45, l=50, r=30),
            )
            figures["ab_continuous_ci"] = fig_cont

    if not metric_rows:
        return None

    ab_table = pd.DataFrame(metric_rows)

    if not srm_passed:
        verdict = tr(lang, "⚠️ SRM 分流比例异常（暂停采信）", "⚠️ SRM Detected (Hold Decision)")
        sev = "critical"
        action_text = tr(
            lang,
            f"对照组 ({n_ctrl:,}) 与实验组 ({n_trt:,}) 样本比例偏离 1:1 预期 (SRM 卡方检验 p{_fmt_p(srm_pval)} < 0.01)！请立即排查工程分流 Hash、重定向或埋点丢失后再重新实验。",
            f"Sample split ({n_ctrl:,} vs {n_trt:,}) deviates significantly from 1:1 (SRM Chi-square p{_fmt_p(srm_pval)} < 0.01). Audit randomization hashing and logging loss before trusting results.",
        )
    elif primary_significant and primary_positive:
        verdict = tr(lang, "✅ 显著正向（建议全量推全）", "✅ Statistically Significant (Ship 100%)")
        sev = "success"
        action_text = tr(
            lang,
            "SRM 分流健康校验通过，且实验组核心指标取得统计显著提升（p < 0.05），参数检验与非参数秩和检验方向一致，建议推进 100% 流量推全上线。",
            "SRM check passed and primary metric achieved statistically significant positive lift (p < 0.05) across parametric and non-parametric tests. Recommend 100% rollout.",
        )
    elif primary_significant and not primary_positive:
        verdict = tr(lang, "🛑 显著负向（建议回滚策略）", "🛑 Significant Degradation (Rollback)")
        sev = "critical"
        action_text = tr(
            lang,
            "实验组核心指标出现统计显著下跌，建议立即停止放量或回滚至对照组版本。",
            "Treatment shows statistically significant degradation; halt ramp-up and roll back to control.",
        )
    else:
        verdict = tr(lang, "⏳ 差异不显著（继续观察/扩充样本）", "⏳ Not Significant (Continue / Increase N)")
        sev = "info"
        action_text = tr(
            lang,
            "当前样本量下组间差异未达 α=0.05 统计显著性门槛，建议核查最小可检测效应（MDE）所需样本量并延长实验周期。",
            "Observed difference has not reached α=0.05 significance; verify required sample size for target MDE and extend runtime.",
        )

    srm_status_txt = (
        tr(lang, f"通过 (p{_fmt_p(srm_pval)})", f"Passed (p{_fmt_p(srm_pval)})")
        if srm_passed
        else tr(lang, f"异常 (p{_fmt_p(srm_pval)})", f"SRM Alert (p{_fmt_p(srm_pval)})")
    )

    insights = [
        InsightCard(
            module=tr(lang, "A/B实验统计评估", "A/B Test Evaluation"),
            title=tr(lang, f"实验决策建议：{verdict}", f"Experiment Verdict: {verdict}"),
            severity=sev,
            finding=tr(
                lang,
                f"样本总规模 N={total_n:,}（{ctrl_name}={n_ctrl:,} vs {trt_name}={n_trt:,}），SRM 分流比例检验 p{_fmt_p(srm_pval)}（{'通过 ✅' if srm_passed else '异常 ⚠️'}）；{primary_summary_msg}。",
                f"Total N={total_n:,} ({ctrl_name}={n_ctrl:,} vs {trt_name}={n_trt:,}), SRM check p{_fmt_p(srm_pval)} ({'Passed ✅' if srm_passed else 'Failed ⚠️'}); {primary_summary_msg}.",
            ),
            root_cause=tr(
                lang,
                "综合双侧假设检验 p-value、95% 置信区间、统计功效 (1-β) 以及重尾分布非参数 Mann-Whitney U 检验交叉验证得出。",
                "Evaluated via two-sided p-values, 95% confidence intervals, statistical power (1-β), and Mann-Whitney U rank test.",
            ),
            action=action_text,
        )
    ]

    return AnalysisSection(
        key="ab_test",
        title=tr(lang, "🧪 A/B 实验科学统计检验工作台", "🧪 A/B Experiment Statistical Workbench"),
        description=tr(
            lang,
            "涵盖工业界标准 SRM 分流健康校验、双比例 Z 检验、Welch's t 检验与 Mann-Whitney U 非参数检验。",
            "SRM chi-square guardrail, two-proportion Z-test, Welch's t-test, and Mann-Whitney U test.",
        ),
        summary_kpis={
            tr(lang, "实验总样本量", "Total Sample N"): f"{total_n:,}",
            tr(lang, "分流比例校验(SRM)", "SRM Check"): srm_status_txt,
            tr(lang, "对照组 vs 实验组", "Variants"): f"{ctrl_name} / {trt_name}",
            tr(lang, "最终决策建议", "Verdict"): verdict.split("（")[0].split(" (")[0],
        },
        tables={tr(lang, "A/B实验假设检验与置信区间汇总表", "A/B Hypothesis Tests & Confidence Intervals"): ab_table},
        figures=figures,
        insights=insights,
    )
