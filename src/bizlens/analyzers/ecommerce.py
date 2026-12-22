"""Ecommerce & Retail Business Analytics Suite: GMV Formula Decomposition, 8-Grid RFM, Pareto ABC."""

from __future__ import annotations

from typing import Optional
import pandas as pd
import plotly.graph_objects as go

from bizlens.core.i18n import tr
from bizlens.core.models import AnalysisSection, InsightCard, SchemaMapping
from bizlens.core.dates import parse_datetime_series, safe_span_days


PLOTLY_TEMPLATE = "plotly_white"


def _assign_rfm_segment(r_high: int, f_high: int, m_high: int, lang: str = "zh") -> str:
    zh_map = {
        (1, 1, 1): "重要价值客户",
        (1, 0, 1): "重要发展客户",
        (0, 1, 1): "重要保持客户",
        (0, 0, 1): "重要挽留客户",
        (1, 1, 0): "一般价值客户",
        (1, 0, 0): "一般发展客户",
        (0, 1, 0): "一般保持客户",
        (0, 0, 0): "一般挽留客户",
    }
    en_map = {
        (1, 1, 1): "Champions (VIP)",
        (1, 0, 1): "High-Spend Potential",
        (0, 1, 1): "At-Risk Loyal VIP",
        (0, 0, 1): "Cant-Lose High-Value",
        (1, 1, 0): "Frequent Regulars",
        (1, 0, 0): "Recent Newcomers",
        (0, 1, 0): "Hibernating Regulars",
        (0, 0, 0): "Churned Low-Value",
    }
    target_map = en_map if lang == "en" else zh_map
    return target_map.get((r_high, f_high, m_high), tr(lang, "其他客户", "Other"))


RFM_STRATEGIES_ZH: dict[str, str] = {
    "重要价值客户": "核心VIP资产：提供专属权益、新品优先体验与一对一管家服务，维系高复购",
    "重要发展客户": "高客单潜力客：通过满减连带券、会员积分商城引导缩短复购周期",
    "重要保持客户": "高危沉睡VIP：历史高频高额但近期断购，立即触发定向高额召回券与流失访谈",
    "重要挽留客户": "大单流失预警：曾有高额消费但长期未复购，推送换季爆品唤醒短信/企微触达",
    "一般价值客户": "高频低客单熟客：通过套装组合、阶梯满减门槛提升笔单价 (Cross-sell/Up-sell)",
    "一般发展客户": "近期首单新客：把握首单后 15-30 天黄金复购窗口期，发放二单专享礼遇",
    "一般保持客户": "沉睡老客：低成本公众号/App Push 触达，结合清仓大促激活",
    "一般挽留客户": "长尾流失客：控制获客与营销补贴成本，仅在大促节点做自动化广撒网触达",
}

RFM_STRATEGIES_EN: dict[str, str] = {
    "Champions (VIP)": "Core VIPs: Offer exclusive perks, early access, and concierge retention programs",
    "High-Spend Potential": "High-ticket buyers: Shorten repeat purchase cycle via loyalty rewards & bundle coupons",
    "At-Risk Loyal VIP": "Dormant frequent VIPs: Trigger urgent personalized win-back offers & churn outreach",
    "Cant-Lose High-Value": "Dormant big spenders: Launch targeted hero-product reactivation campaigns immediately",
    "Frequent Regulars": "High-frequency low-AOV: Increase basket size via tiered thresholds & cross-sell bundles",
    "Recent Newcomers": "Recent 1st-time buyers: Capture 15-30d second-order window with onboarding vouchers",
    "Hibernating Regulars": "Dormant regulars: Use low-cost push/email blasts during seasonal clearance",
    "Churned Low-Value": "Long-tail churned: Minimize subsidy spend; include only in zero-marginal-cost broadcasts",
}


def run_ecommerce_analysis(
    df: pd.DataFrame,
    schema: SchemaMapping,
    lang: str = "zh",
) -> Optional[AnalysisSection]:
    """Execute GMV formula decomposition, 8-segment RFM modeling, and Pareto 80/20 ABC analysis."""
    if not schema.metric:
        return None
    # GMV/RFM only make sense for money-like metrics; a chart snapshot
    # whose metric is 评论数/播放量 is not an order table (round 3 AcFun).
    import re as _re
    if not _re.search(
        r"(amount|revenue|sales|gmv|pay|price|income|spend|value|金额|成交|实付|营收|销售额|收入|消费|客单|总价|付费)",
        schema.metric, flags=_re.IGNORECASE,
    ):
        return None

    can_rfm = bool(schema.user_id and schema.timestamp and schema.metric)
    can_pareto = bool(schema.item_id and schema.metric)
    if not can_rfm and not can_pareto:
        return None

    work = df.copy()
    work["_val"] = pd.to_numeric(work[schema.metric], errors="coerce").fillna(0.0)
    paid = work[work["_val"] > 0].copy()
    if len(paid) < 30:
        # RFM/Pareto on a handful of rows produces nonsense segments.
        return None

    tables: dict[str, pd.DataFrame] = {}
    figures: dict[str, go.Figure] = {}
    insights: list[InsightCard] = []
    exports: dict[str, pd.DataFrame] = {}
    kpis: dict[str, object] = {}

    total_gmv = float(paid["_val"].sum())
    kpis[tr(lang, "累计总成交额(GMV)", "Total GMV")] = f"{total_gmv:,.2f}"

    # Negative amounts are refunds/returns: excluded from GMV, but never
    # silently — surface count, amount and rate so revenue is not overstated.
    refunds = work[work["_val"] < 0]
    if len(refunds) > 0:
        refund_amt = float(-refunds["_val"].sum())
        refund_rate = len(refunds) / max(1, len(paid) + len(refunds)) * 100.0
        kpis[tr(lang, "退款/退货单数", "Refund Orders")] = f"{len(refunds):,}"
        kpis[tr(lang, "退款金额", "Refund Amount")] = f"{refund_amt:,.2f}"
        kpis[tr(lang, "净成交额(GMV-退款)", "Net GMV")] = f"{total_gmv - refund_amt:,.2f}"
        insights.append(InsightCard(
            module=tr(lang, "电商RFM用户分层", "Ecommerce"),
            title=tr(lang, f"检测到 {len(refunds):,} 笔退款/负金额订单（退款率 {refund_rate:.1f}%）",
                     f"{len(refunds):,} refund/negative orders detected ({refund_rate:.1f}% of orders)"),
            severity="warning" if refund_rate >= 5.0 else "info",
            finding=tr(lang,
                       f"负金额订单共 {len(refunds):,} 笔、合计 {refund_amt:,.2f}，已从 GMV 中剔除；净成交额为 {total_gmv - refund_amt:,.2f}。若负金额代表其他业务含义（如冲正），请核对口径。",
                       f"{len(refunds):,} negative-amount orders totalling {refund_amt:,.2f} were excluded from GMV; net GMV is {total_gmv - refund_amt:,.2f}."),
            root_cause=tr(lang, "退款退货、订单取消冲正或录入符号错误均会产生负金额记录。",
                          "Returns, cancellations, or sign errors produce negative-amount records."),
            action=tr(lang, "按退款原因/商品/渠道拆解退款率，优先治理高退款商品与履约问题。",
                      "Break the refund rate down by reason, product and channel; fix high-refund SKUs first."),
        ))

    if can_rfm and schema.user_id and schema.timestamp:
        paid["_dt"] = parse_datetime_series(paid[schema.timestamp])
        paid_valid = paid.dropna(subset=["_dt", schema.user_id]).copy()

        has_repeat_orders = (not paid_valid.empty) and (
            int(paid_valid[schema.user_id].nunique()) < len(paid_valid)
            or (schema.group_col is None and len(paid_valid) > 0)
        )
        if not paid_valid.empty and schema.group_col is not None and int(paid_valid[schema.user_id].nunique()) == len(paid_valid):
            has_repeat_orders = False

        if has_repeat_orders:
            order_col = schema.order_id if (schema.order_id and schema.order_id in paid_valid.columns) else None
            total_buyers = int(paid_valid[schema.user_id].nunique())
            total_orders = int(paid_valid[order_col].nunique()) if order_col else len(paid_valid)
            aov = total_gmv / max(1, total_orders)
            arpu = total_gmv / max(1, total_buyers)
            freq_avg = total_orders / max(1, total_buyers)

            kpis[tr(lang, "成交用户数", "Active Buyers")] = f"{total_buyers:,}"
            kpis[tr(lang, "总成交订单数", "Total Orders")] = f"{total_orders:,}"
            kpis[tr(lang, "平均笔单价(AOV)", "Avg Order Value (AOV)")] = f"{aov:,.2f}"
            kpis[tr(lang, "人均贡献(ARPU)", "ARPU")] = f"{arpu:,.2f}"

            span_days = safe_span_days(paid_valid["_dt"])
            if span_days >= 75:
                paid_valid["_period"] = paid_valid["_dt"].dt.to_period("M").astype(str)
            elif span_days >= 21:
                paid_valid["_period"] = paid_valid["_dt"].dt.to_period("W").apply(lambda p: str(p.start_time.date()))
            else:
                paid_valid["_period"] = paid_valid["_dt"].dt.strftime("%Y-%m-%d")

            c_per = tr(lang, "周期", "Period")
            c_gmv = tr(lang, "GMV总额", "GMV")
            c_buy = tr(lang, "成交用户数(Buyers)", "Buyers")
            c_ord = tr(lang, "订单笔数(Orders)", "Orders")
            c_frq = tr(lang, "人均购买频次(F)", "Frequency (F)")
            c_aov = tr(lang, "平均笔单价(AOV)", "AOV")
            c_arpu = tr(lang, "人均消费额(ARPU)", "ARPU")

            gmv_rows: list[dict] = []
            for per, grp in paid_valid.groupby("_period"):
                b_cnt = int(grp[schema.user_id].nunique())
                o_cnt = int(grp[order_col].nunique()) if order_col else len(grp)
                g_sum = float(grp["_val"].sum())
                gmv_rows.append(
                    {
                        c_per: str(per),
                        c_gmv: round(g_sum, 2),
                        c_buy: b_cnt,
                        c_ord: o_cnt,
                        c_frq: round(o_cnt / max(1, b_cnt), 2),
                        c_aov: round(g_sum / max(1, o_cnt), 2),
                        c_arpu: round(g_sum / max(1, b_cnt), 2),
                    }
                )
            gmv_decomp_df = pd.DataFrame(gmv_rows).sort_values(c_per).reset_index(drop=True)
            tables[
                tr(
                    lang,
                    "GMV黄金公式拆解表 (GMV = 用户数 × 频次 × 笔单价)",
                    "GMV Formula Decomposition (GMV = Buyers × Frequency × AOV)",
                )
            ] = gmv_decomp_df

            if len(gmv_decomp_df) >= 2:
                fig_gmv = go.Figure()
                fig_gmv.add_trace(
                    go.Bar(
                        x=gmv_decomp_df[c_per],
                        y=gmv_decomp_df[c_buy],
                        name=tr(lang, "成交用户数", "Buyers"),
                        marker_color="#3B82F6",
                    )
                )
                fig_gmv.add_trace(
                    go.Scatter(
                        x=gmv_decomp_df[c_per],
                        y=gmv_decomp_df[c_aov],
                        name=tr(lang, "平均笔单价 (AOV)", "AOV"),
                        yaxis="y2",
                        mode="lines+markers",
                        line=dict(color="#10B981", width=3),
                    )
                )
                fig_gmv.update_layout(
                    title=tr(
                        lang,
                        "GMV 驱动因子趋势：成交用户数 vs 平均笔单价 (AOV)",
                        "GMV Drivers Trend: Active Buyers vs AOV",
                    ),
                    yaxis=dict(title=tr(lang, "成交用户数", "Buyers")),
                    yaxis2=dict(title="AOV", overlaying="y", side="right", showgrid=False),
                    template=PLOTLY_TEMPLATE,
                    height=390,
                    legend=dict(orientation="h", y=1.12),
                    margin=dict(t=65, b=45, l=50, r=50),
                )
                figures["gmv_drivers"] = fig_gmv

            ref_date = paid_valid["_dt"].max() + pd.Timedelta(days=1)
            if order_col:
                rfm = (
                    paid_valid.groupby(schema.user_id, as_index=False)
                    .agg(last_purchase=("_dt", "max"), F=(order_col, "nunique"), M=("_val", "sum"))
                )
            else:
                rfm = (
                    paid_valid.groupby(schema.user_id, as_index=False)
                    .agg(last_purchase=("_dt", "max"), F=("_val", "count"), M=("_val", "sum"))
                )
            rfm["R_days"] = (ref_date - rfm["last_purchase"]).dt.days
            rfm["M"] = rfm["M"].round(2)

            r_thresh = float(rfm["R_days"].median())
            f_med = float(rfm["F"].median())
            f_thresh = f_med if f_med > 1.0 else float(rfm["F"].mean())
            m_thresh = float(rfm["M"].median())

            rfm["R_high"] = (rfm["R_days"] <= r_thresh).astype(int)
            rfm["F_high"] = (rfm["F"] > f_thresh).astype(int)
            rfm["M_high"] = (rfm["M"] > m_thresh).astype(int)

            strat_map = RFM_STRATEGIES_EN if lang == "en" else RFM_STRATEGIES_ZH
            c_seg = tr(lang, "RFM分层", "RFM Segment")
            c_strat = tr(lang, "建议运营策略", "Recommended Strategy")

            rfm[c_seg] = [
                _assign_rfm_segment(r, f, m, lang=lang)
                for r, f, m in zip(rfm["R_high"], rfm["F_high"], rfm["M_high"])
            ]
            rfm[c_strat] = rfm[c_seg].map(strat_map)

            c_ucnt = tr(lang, "用户数", "Users")
            c_ravg = tr(lang, "平均未购天数_R", "Avg Recency (Days)")
            c_favg = tr(lang, "平均频次_F", "Avg Frequency")
            c_mavg = tr(lang, "人均消费_M", "Avg Monetary")
            c_msum = tr(lang, "累计贡献GMV", "Total GMV")
            c_upct = tr(lang, "用户占比(%)", "User Share (%)")
            c_gpct = tr(lang, "GMV贡献占比(%)", "GMV Share (%)")

            rfm_summary = (
                rfm.groupby(c_seg, as_index=False)
                .agg(
                    **{
                        c_ucnt: (schema.user_id, "count"),
                        c_ravg: ("R_days", "mean"),
                        c_favg: ("F", "mean"),
                        c_mavg: ("M", "mean"),
                        c_msum: ("M", "sum"),
                    }
                )
            )
            rfm_summary[c_upct] = (rfm_summary[c_ucnt] / max(1, len(rfm)) * 100.0).round(2)
            rfm_summary[c_gpct] = (rfm_summary[c_msum] / max(1e-9, total_gmv) * 100.0).round(2)
            rfm_summary[c_ravg] = rfm_summary[c_ravg].round(1)
            rfm_summary[c_favg] = rfm_summary[c_favg].round(2)
            rfm_summary[c_mavg] = rfm_summary[c_mavg].round(2)
            rfm_summary[c_msum] = rfm_summary[c_msum].round(2)
            rfm_summary[tr(lang, "推荐运营动作", "Action Playbook")] = rfm_summary[c_seg].map(strat_map)
            rfm_summary = rfm_summary.sort_values(c_msum, ascending=False).reset_index(drop=True)

            tables[tr(lang, "RFM八大用户价值分层汇总表", "8-Segment RFM Customer Value Summary")] = rfm_summary

            # Threshold transparency: publish the exact cut points used,
            # so the segmentation is auditable and reproducible.
            tables[tr(lang, "RFM分层阈值说明表", "RFM Segmentation Thresholds")] = pd.DataFrame(
                [
                    {
                        tr(lang, "维度", "Dimension"): tr(lang, "R 最近购买（天）", "R Recency (days)"),
                        tr(lang, "切分阈值", "Threshold"): round(r_thresh, 2),
                        tr(lang, "高价值判定", "High-Value Rule"): tr(lang, f"未购天数 ≤ {r_thresh:.1f} 天", f"days since last purchase <= {r_thresh:.1f}"),
                        tr(lang, "阈值来源", "Source"): tr(lang, "全体用户中位数", "Median across users"),
                    },
                    {
                        tr(lang, "维度", "Dimension"): tr(lang, "F 购买频次（次）", "F Frequency (orders)"),
                        tr(lang, "切分阈值", "Threshold"): round(f_thresh, 2),
                        tr(lang, "高价值判定", "High-Value Rule"): tr(lang, f"频次 > {f_thresh:.2f} 次", f"frequency > {f_thresh:.2f}"),
                        tr(lang, "阈值来源", "Source"): tr(
                            lang,
                            "全体用户中位数" if f_med > 1.0 else "中位数≤1 时改用均值（避免无人达标）",
                            "Median across users" if f_med > 1.0 else "Mean (median<=1 fallback)",
                        ),
                    },
                    {
                        tr(lang, "维度", "Dimension"): tr(lang, "M 累计消费金额", "M Monetary (total spend)"),
                        tr(lang, "切分阈值", "Threshold"): round(m_thresh, 2),
                        tr(lang, "高价值判定", "High-Value Rule"): tr(lang, f"累计消费 > {m_thresh:,.2f}", f"total spend > {m_thresh:,.2f}"),
                        tr(lang, "阈值来源", "Source"): tr(lang, "全体用户中位数", "Median across users"),
                    },
                ]
            )

            fig_rfm = go.Figure()
            fig_rfm.add_trace(
                go.Bar(
                    x=rfm_summary[c_seg],
                    y=rfm_summary[c_upct],
                    name=tr(lang, "用户人数占比 (%)", "User Share (%)"),
                    marker_color="#93C5FD",
                    text=[f"{v:.1f}%" for v in rfm_summary[c_upct]],
                    textposition="outside",
                )
            )
            fig_rfm.add_trace(
                go.Bar(
                    x=rfm_summary[c_seg],
                    y=rfm_summary[c_gpct],
                    name=tr(lang, "GMV营收贡献占比 (%)", "GMV Share (%)"),
                    marker_color="#1D4ED8",
                    text=[f"{v:.1f}%" for v in rfm_summary[c_gpct]],
                    textposition="outside",
                )
            )
            fig_rfm.update_layout(
                title=tr(
                    lang,
                    "RFM 八大用户分层：人数占比 vs GMV 贡献占比对比",
                    "RFM Segmentation: User Share (%) vs GMV Contribution (%)",
                ),
                barmode="group",
                yaxis=dict(
                    title=tr(lang, "占比 (%)", "Share (%)"),
                    range=[0, max(float(rfm_summary[c_gpct].max()), float(rfm_summary[c_upct].max())) * 1.22],
                ),
                template=PLOTLY_TEMPLATE,
                height=420,
                legend=dict(orientation="h", y=1.12),
                margin=dict(t=65, b=55, l=45, r=25),
            )
            figures["rfm_distribution"] = fig_rfm

            risk_labels = (
                ["At-Risk Loyal VIP", "Cant-Lose High-Value"]
                if lang == "en"
                else ["重要保持客户", "重要挽留客户"]
            )
            vip_label = "Champions (VIP)" if lang == "en" else "重要价值客户"

            churn_vip_df = (
                rfm[rfm[c_seg].isin(risk_labels)]
                .sort_values("M", ascending=False)
                .rename(
                    columns={
                        "last_purchase": tr(lang, "最近一次购买时间", "Last Purchase Date"),
                        "R_days": tr(lang, "沉睡未购天数(R)", "Dormant Days (R)"),
                        "F": tr(lang, "历史购买次数(F)", "Orders (F)"),
                        "M": tr(lang, "历史累计消费额(M)", "Total Spend (M)"),
                    }
                )
                .drop(columns=["R_high", "F_high", "M_high"])
                .reset_index(drop=True)
            )
            last_p_col = tr(lang, "最近一次购买时间", "Last Purchase Date")
            if not churn_vip_df.empty:
                churn_vip_df[last_p_col] = churn_vip_df[last_p_col].dt.strftime("%Y-%m-%d")
                exports["rfm_high_value_churn_risk_users"] = churn_vip_df

            vip_mask = rfm_summary[c_seg] == vip_label
            vip_user_pct = float(rfm_summary.loc[vip_mask, c_upct].sum())
            vip_gmv_pct = float(rfm_summary.loc[vip_mask, c_gpct].sum())
            # Tiny-but-nonzero shares must not round to a misleading "0.0%".
            vip_user_pct_str = f"{vip_user_pct:.2f}" if 0 < vip_user_pct < 0.05 else f"{vip_user_pct:.1f}"
            vip_gmv_pct_str = f"{vip_gmv_pct:.2f}" if 0 < vip_gmv_pct < 0.05 else f"{vip_gmv_pct:.1f}"

            risk_mask = rfm_summary[c_seg].isin(risk_labels)
            risk_cnt = int(rfm_summary.loc[risk_mask, c_ucnt].sum())
            risk_gmv = float(rfm_summary.loc[risk_mask, c_msum].sum())
            risk_gmv_pct = float(rfm_summary.loc[risk_mask, c_gpct].sum())

            insights.append(
                InsightCard(
                    module=tr(lang, "电商RFM用户分层", "RFM Customer Segmentation"),
                    title=tr(
                        lang,
                        f"识别出 {risk_cnt:,} 名高价值沉睡/流失预警客户（历史贡献 {risk_gmv_pct:.1f}% GMV）",
                        f"Identified {risk_cnt:,} high-value churn-risk customers ({risk_gmv_pct:.1f}% of historical GMV)",
                    ),
                    severity="warning" if risk_gmv_pct >= 15.0 else "info",
                    finding=(
                        tr(
                            lang,
                            f"核心【重要价值客户】以 {vip_user_pct_str}% 的人数贡献了 {vip_gmv_pct_str}% 的总营收；同时【重要保持+重要挽留客户】共 {risk_cnt:,} 人（平均未购超过 {r_thresh:.0f} 天），历史累计贡献 {risk_gmv:,.2f}。",
                            f"Champions ({vip_user_pct_str}% of users) drive {vip_gmv_pct_str}% of GMV, while {risk_cnt:,} high-value dormant VIPs (inactive >{r_thresh:.0f} days) represent {risk_gmv:,.2f} in at-risk historical spend.",
                        )
                        if vip_user_pct > 0
                        else tr(
                            lang,
                            f"当前暂无同时满足高频、高额、近期活跃的【重要价值客户】，客群结构偏新客/低频；【重要保持+重要挽留客户】共 {risk_cnt:,} 人，历史累计贡献 {risk_gmv:,.2f}，样本或复购深度不足时 RFM 分层仅供参考。",
                            f"No Champions segment yet (no users are simultaneously recent, frequent, and high-spend); {risk_cnt:,} high-value dormant users represent {risk_gmv:,.2f} in historical spend. Treat RFM tiers as indicative when repeat depth is thin.",
                        )
                    ),
                    root_cause=tr(
                        lang,
                        f"大盘人均购买频次为 {freq_avg:.2f} 次，部分高客单老客在完成前期多笔复购后进入沉睡期，缺乏针对性的生命周期唤醒触达。",
                        f"Overall purchase frequency averages {freq_avg:.2f}x; high-spend cohorts lapsed after initial repeat orders due to missing lifecycle reactivation triggers.",
                    ),
                    action=tr(
                        lang,
                        "系统已自动提取《高价值流失预警用户名单 (rfm_high_value_churn_risk_users.csv)》，建议立即导入 CRM / 企微私域，按历史消费额阶梯定向发放专属回归礼金券，并追踪 7 日召回转化率。",
                        "Import the exported `rfm_high_value_churn_risk_users.csv` into CRM immediately for tiered win-back incentives and track 7-day reactivation lift.",
                    ),
                )
            )

    if can_pareto and schema.item_id:
        item_col = schema.item_id
        c_rev = tr(lang, "营收总额", "Total Revenue")
        c_cnt = tr(lang, "成交笔数", "Transactions")
        c_rpct = tr(lang, "营收占比(%)", "Revenue Share (%)")
        c_cpct = tr(lang, "累计营收占比(%)", "Cumulative Share (%)")
        c_abc = tr(lang, "ABC分类", "ABC Tier")

        pareto_df = (
            paid.groupby(item_col, as_index=False)
            .agg(**{c_rev: ("_val", "sum"), c_cnt: ("_val", "count")})
            .sort_values(c_rev, ascending=False)
            .reset_index(drop=True)
        )
        pareto_df[c_rev] = pareto_df[c_rev].round(2)
        # Denominator is the Pareto table's own total: rows with a missing
        # item id are dropped by groupby, and dividing by overall GMV made
        # shares sum to <100% (Online Retail: C tier "0 items, 12.9%").
        pareto_total = float(pareto_df[c_rev].sum())
        pareto_df[c_rpct] = (pareto_df[c_rev] / max(1e-9, pareto_total) * 100.0).round(2)
        pareto_df[c_cpct] = pareto_df[c_rpct].cumsum().round(2)

        def _abc_grade(cum_pct: float, rank_idx: int) -> str:
            if rank_idx == 0 or cum_pct <= 80.0:
                return tr(lang, "A类 (核心头部 0-80%)", "Tier A (Top 80% Core)")
            if cum_pct <= 95.0:
                return tr(lang, "B类 (腰部主力 80-95%)", "Tier B (Mid 80-95%)")
            return tr(lang, "C类 (长尾末位 95-100%)", "Tier C (Long-Tail 95-100%)")

        pareto_df[c_abc] = [_abc_grade(cp, idx) for idx, cp in enumerate(pareto_df[c_cpct])]
        tables[tr(lang, "商品/标的帕累托 ABC 分级明细表", "Pareto 80/20 ABC Item Classification")] = pareto_df.head(50)
        exports["pareto_abc_classification"] = pareto_df

        plot_p = pareto_df.head(25)
        fig_pareto = go.Figure()
        fig_pareto.add_trace(
            go.Bar(
                x=plot_p[item_col].astype(str),
                y=plot_p[c_rev],
                name=c_rev,
                marker_color="#2563EB",
            )
        )
        fig_pareto.add_trace(
            go.Scatter(
                x=plot_p[item_col].astype(str),
                y=plot_p[c_cpct],
                name=c_cpct,
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#EF4444", width=3),
            )
        )
        fig_pareto.update_layout(
            title=tr(
                lang,
                f"帕累托 (80/20 二八法则) ABC 价值分布图 (Top {len(plot_p)})",
                f"Pareto (80/20) ABC Revenue Concentration (Top {len(plot_p)})",
            ),
            yaxis=dict(title=f"{schema.metric}"),
            yaxis2=dict(title=c_cpct, overlaying="y", side="right", range=[0, 105], showgrid=False),
            template=PLOTLY_TEMPLATE,
            height=430,
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=65, b=85, l=50, r=50),
        )
        figures["pareto_curve"] = fig_pareto

        total_items = len(pareto_df)
        a_prefix = "Tier A" if lang == "en" else "A类"
        c_prefix = "Tier C" if lang == "en" else "C类"
        a_items = int((pareto_df[c_abc].str.startswith(a_prefix)).sum())
        c_items = int((pareto_df[c_abc].str.startswith(c_prefix)).sum())
        a_item_pct = a_items / max(1, total_items) * 100.0
        a_rev_pct = float(pareto_df.loc[pareto_df[c_abc].str.startswith(a_prefix), c_rpct].sum())
        c_rev_pct = float(pareto_df.loc[pareto_df[c_abc].str.startswith(c_prefix), c_rpct].sum())

        kpis[tr(lang, "A类核心商品占比", "Tier-A Core Items")] = f"{a_items}/{total_items} ({a_item_pct:.1f}%)"

        insights.append(
            InsightCard(
                module=tr(lang, "帕累托ABC商品分析", "Pareto ABC Analysis"),
                title=tr(
                    lang,
                    f"前 {a_item_pct:.1f}% 的 A 类头部商品贡献了 {a_rev_pct:.1f}% 的总营收",
                    f"Top {a_item_pct:.1f}% Tier-A items generate {a_rev_pct:.1f}% of total revenue",
                ),
                severity="success" if 10.0 <= a_item_pct <= 35.0 else "info",
                finding=tr(
                    lang,
                    f"共评估 {total_items} 个 `{item_col}`：其中 A 类核心爆品 {a_items} 个（贡献 {a_rev_pct:.1f}% 营收），C 类长尾商品 {c_items} 个（仅贡献约 {c_rev_pct:.1f}% 营收）。",
                    f"Evaluated {total_items} `{item_col}` items: {a_items} Tier-A hero items drive {a_rev_pct:.1f}% of revenue, while {c_items} Tier-C tail items contribute only {c_rev_pct:.1f}%.",
                ),
                root_cause=tr(
                    lang,
                    f"Top 1 单品【{pareto_df.loc[0, item_col]}】单品占比达 {pareto_df.loc[0, c_rpct]:.1f}%，呈现显著的头部集中效应。",
                    f"#1 item [{pareto_df.loc[0, item_col]}] alone accounts for {pareto_df.loc[0, c_rpct]:.1f}% of total volume.",
                ),
                action=tr(
                    lang,
                    "A 类爆品需建立安全库存红线严防断货，并作为引流主推款搭配 B 类潜力品做关联连带（Bundle）；针对 C 类长尾滞销品建议结合库存周转清理淘汰 SKU。",
                    "Enforce safety-stock guardrails on Tier-A items and bundle them with Tier-B items; rationalize slow-moving Tier-C SKUs to free working capital.",
                ),
            )
        )

    if not tables and not figures:
        return None

    return AnalysisSection(
        key="ecommerce",
        title=tr(
            lang,
            "🛍️ 电商零售核心分析 (GMV拆解 / RFM分层 / 帕累托ABC)",
            "🛍️ Retail & Ecommerce Suite (GMV / RFM / Pareto ABC)",
        ),
        description=tr(
            lang,
            "基于经典商业零售模型拆解营收增长公式、构建 RFM 八大用户生命周期分层并识别头部二八爆品。",
            "Decompose GMV growth drivers, segment customer lifecycle via 8-grid RFM, and rank Pareto ABC items.",
        ),
        summary_kpis=kpis,
        tables=tables,
        figures=figures,
        insights=insights,
        actionable_exports=exports,
    )
