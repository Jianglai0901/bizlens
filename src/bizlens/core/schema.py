"""Smart Schema Mapper: Automatic semantic role detection for arbitrary business datasets."""

from __future__ import annotations

import re
from typing import Optional
import numpy as np
import pandas as pd

from bizlens.core.models import SchemaMapping


ROLE_PATTERNS: dict[str, list[str]] = {
    "timestamp": [
        r"(^|_)(date|time|dt|ts|timestamp|created|updated|day|month|pubdate|ctime|mtime|epoch)(_ms|_s|_sec|_millis)?($|_)",
        r"(日期|时间|下单时间|注册时间|发生时间|支付时间|月份|季度)",
    ],
    "user_id": [
        r"(^|_)(user|uid|customer|client|buyer|member|visitor)(_id|id)?($|_)",
        r"(^|_)account(_id|id|_no|no)($|_)",
        r"(用户|买家|客户|会员|访客)(id|编号|号)?",
    ],
    "order_id": [
        r"(^|_)(order|txn|transaction|invoice)(_id|id|_no|no)?($|_)",
        r"(^|_)trade(_id|id|_no|no)($|_)",
        r"(^|_)bill(_id|id|_no|no)($|_)",
        r"(订单|流水|交易)(id|编号|号)?",
    ],
    "metric": [
        r"(^|_)(gmv|amount|pay_amount|revenue|sales|price|payment|cost|spend|spending|expenditure|value|money|total|fee|charges|charge|fare|balance|income|salary|profit|passengers|gross|budget|cnt|count|points|pts|gdp)($|_)",
        r"(金额|实付|营收|销售额|成交额|总价|客单|付费|花费|收入|播放|点赞|收藏|投币|转发|评论数|净值|增长率|热度|指数|评分|净流入|净额|流入资金|用电量|准备金率|调整后|收盘)",
        r"(^|_)(rate|score|rating|popularity|heat|hot_index|heat_index|index|close|open|prevalence)($|_)",
        r"(%|per capita|per 100)",
        r"(^|_)(view|views|like|likes|coin|favorite|share|danmaku|reply)($|_)",
    ],
    "quantity": [
        r"(^|_)(qty|quantity|item_count|units)($|_)",
        r"(数量|件数|销量|购买数)",
    ],
    "item_id": [
        r"(^|_)(product|item|sku|spu|goods)(_id|_name|name|id)?($|_)",
        r"(^|_)(stock_?code|barcode|isbn|asin)($|_)",
        r"(商品|产品|单品|sku|货品)(名称|id|名|编号)?",
    ],
    "event_col": [
        r"(^|_)(event|event_type|event_name|action|stage|step|funnel_step|behavior)($|_)",
        r"(事件|行为|环节|阶段|漏斗|步骤)",
    ],
    "group_col": [
        r"(^|_)(ab_group|exp_group|experiment_group|variant|group|bucket|treatment)($|_)",
        r"(实验组|分组|ab组|测试组|版本组)",
    ],
    "conversion_col": [
        r"(^|_)(converted|is_converted|conversion|is_pay|is_paid|is_buy|purchased|clicked|retained|churn|is_churn|survived)($|_)",
        r"(是否转化|是否付费|是否购买|转化标记|是否留存)",
    ],
}

# Canonical funnel progression order keywords (from top of funnel to bottom)
FUNNEL_STAGE_RANK: list[tuple[int, list[str]]] = [
    (1, ["impression", "expose", "曝光", "展示"]),
    (2, ["visit", "home", "landing", "view", "page_view", "pv", "访问", "首页", "浏览"]),
    (3, ["search", "query", "搜索"]),
    (4, ["detail", "item_view", "product_view", "详情", "商详"]),
    (5, ["cart", "add_to_cart", "favorite", "collect", "加购", "购物车", "收藏"]),
    (6, ["checkout", "order", "submit_order", "下单", "提交订单", "结算"]),
    (7, ["pay", "payment", "purchase", "buy", "complete", "支付", "完成支付", "付款", "成交"]),
]


def _matches_any(col: str, patterns: list[str]) -> bool:
    # Normalize separators so "Customer ID" / "Order-Date" match the same
    # patterns as "customer_id" / "order_date".
    col_low = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", col.strip())
    col_low = re.sub(r"[\s\-\.]+", "_", col_low.lower())  # stat.view -> stat_view
    return any(re.search(pat, col_low, flags=re.IGNORECASE) for pat in patterns)


# Columns that look numeric but are never a business metric: calendar years,
# row counters, postal codes, physical dimensions of a product listing, etc.
# Found by testing 64 real public datasets (flights/healthexp picked `year`,
# Olist payments picked `payment_sequential`, customers picked zip prefix).
_NON_METRIC_PATTERNS = [
    r"(^|_)(year|timepoint|instant|sequential|gameorder|decimal_date)($|_)",
    r"^(years|month|months|season|yr|yrs)$",
    r"(^|_)(epoch|open_time|close_time)(_ms|_s)?($|_)",
    r"(^|_)(zip|zipcode|zip_code|postal|postcode|latitude|longitude|lat|lng|lon)($|_)",
    r"(name|description|title)_(length|lenght)($|_)",
    r"(^|_)(weight|depth)($|_)",
    r"(length|lenght|width|height|weight)_(cm|mm|m|g|kg)($|_)",
    r"^product_.*(length|lenght|width|height|weight)",
    r"(^|_)(row_?id|row_?number|unnamed|pubdate|ctime|mtime|timestamp)($|_)",
    r"^(序号|排名序号|行号)$",
    r"(^|_)(cover|image|img|thumbnail|poster)($|_)",
    r"(cover|image|img|thumbnail|poster)_(x|y|width|height)($|_)",
    r"(^|_)(duration|duration_ms|duration_s|length_ms)($|_)",
]


def _is_non_metric(col: str, df: pd.DataFrame) -> bool:
    if _matches_any(col, _NON_METRIC_PATTERNS):
        return True
    # Bare `index` holding 1..N is a rank sequence (Baidu hotsearch
    # evening snapshot), not a heat index; heat values are large/irregular.
    if col.strip().lower() == "index" and pd.api.types.is_numeric_dtype(df[col]):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) >= 5 and sorted(vals.tolist()) == list(range(1, len(vals) + 1)):
            return True
    # Epoch s/ms numeric columns are time axes even without a time-like
    # name (Binance open_time_ms): integer, high-cardinality, median in
    # the plausible epoch range.
    if pd.api.types.is_numeric_dtype(df[col]):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) >= 20 and (vals % 1 == 0).all():
            med = vals.median()
            if (1e9 <= med <= 2.1e9 or 1e12 <= med <= 2.1e12) and vals.nunique() > len(vals) * 0.5:
                return True
    # X/Y coordinate pair (UCI forest-fires): neither is a metric/target.
    if col.strip().lower() in ("x", "y") and {"x", "y"} <= {str(c).strip().lower() for c in df.columns}:
        return True
    return False


def _is_parseable_datetime(series: pd.Series, sample_size: int = 200) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    sample = non_null.head(sample_size)
    # Bare month names ("Jan"/"Feb") parse as dates in some pandas versions
    # but carry no year; a real timestamp column contains digits.
    if sample.str.contains(r"\d", regex=True).mean() < 0.8:
        return False
    # Reject pure numbers disguised as strings unless formatted like YYYYMMDD
    if sample.str.fullmatch(r"\d+(\.\d+)?").mean() > 0.8:
        if not sample.str.fullmatch(r"20\d{6}").mean() > 0.8:
            return False
    if sample.str.contains(r"\d{4}年(\d{1,2}月|第?\d)", regex=True).mean() >= 0.8:
        return True
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _compact_date_kind(series: pd.Series) -> Optional[str]:
    """Detect YYYYMM / YYYYMMDD compact dates (NBS macro, SSE margin tables).

    Only the shape is checked here; callers require a time-like column name
    so plain 6/8-digit IDs are not mistaken for dates.
    """
    vals = series.dropna()
    if vals.empty:
        return None
    if pd.api.types.is_numeric_dtype(vals):
        nums = pd.to_numeric(vals, errors="coerce").dropna()
        if nums.empty or not (nums == nums.astype("int64")).all():
            return None
        text = nums.astype("int64").astype(str)
    else:
        text = vals.astype(str).str.strip()
    for kind, pattern in (("yyyymmdd", r"(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])"),
                          ("yyyymm", r"(19|20)\d{2}(0[1-9]|1[0-2])")):
        if text.str.fullmatch(pattern).mean() > 0.9:
            return kind
    return None


def _is_binary_series(series: pd.Series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return False
    uniq = set(non_null.unique().tolist())
    if len(uniq) != 2:
        return False
    allowed = {0, 1, 0.0, 1.0, True, False, "0", "1", "true", "false", "yes", "no", "是", "否"}
    norm = {str(v).lower() if isinstance(v, str) else v for v in uniq}
    return norm.issubset(allowed)


def normalize_stage_keywords(
    stage_keywords: "list[list[str]] | dict | None",
) -> list[tuple[int, list[str]]]:
    """Normalize custom funnel keywords to (rank, keywords) pairs.

    Accepts a list of keyword groups in funnel order
    (``[["挂号"], ["就诊"], ["缴费"]]``) or a dict mapping rank/position to
    keywords. ``None`` returns the built-in dictionary unchanged.
    """
    if not stage_keywords:
        return FUNNEL_STAGE_RANK
    if isinstance(stage_keywords, dict):
        items = sorted(stage_keywords.items(), key=lambda kv: str(kv[0]))
        groups = [v if isinstance(v, list) else [v] for _, v in items]
    else:
        groups = [g if isinstance(g, list) else [g] for g in stage_keywords]
    return [(i + 1, [str(k).lower() for k in g]) for i, g in enumerate(groups) if g]


def order_funnel_stages(
    df: pd.DataFrame,
    event_col: str,
    user_col: Optional[str] = None,
    stage_keywords: "list[list[str]] | dict | None" = None,
) -> list[str]:
    """Order funnel stages using semantic progression first, falling back to user reach descending.

    ``stage_keywords`` overrides the built-in dictionary (e.g. medical or
    education funnels); when omitted, behavior is exactly as before.
    """
    rank_table = normalize_stage_keywords(stage_keywords)
    stages = [str(x) for x in df[event_col].dropna().unique().tolist()]
    if not stages:
        return []

    if user_col and user_col in df.columns:
        counts = df.groupby(event_col)[user_col].nunique().to_dict()
    else:
        counts = df[event_col].value_counts().to_dict()

    def stage_sort_key(stage_name: str) -> tuple[int, float]:
        s_low = stage_name.lower()
        matched_rank = 99
        for rank, keywords in rank_table:
            if any(kw in s_low for kw in keywords):
                matched_rank = rank
                break
        # Primary: matched semantic rank (if most stages match), Secondary: descending volume
        return (matched_rank, -float(counts.get(stage_name, 0)))

    matched_count = sum(1 for st in stages if stage_sort_key(st)[0] < 99)
    if matched_count >= 2:
        # Known funnel stages present: unmatched events (埋点噪声/未知事件)
        # are not funnel steps; keeping them as a final stage destroys
        # the end-to-end conversion rate.
        known = [st for st in stages if stage_sort_key(st)[0] < 99]
        return sorted(known, key=stage_sort_key)
    # Pure data-driven fallback: descending reach
    return sorted(stages, key=lambda st: -float(counts.get(st, 0)))


class SmartSchemaMapper:
    """Heuristic + statistical column role detector."""

    @classmethod
    def infer(cls, df: pd.DataFrame, funnel_stage_keywords=None) -> SchemaMapping:
        mapping = SchemaMapping()
        if df.empty:
            return mapping

        used_cols: set[str] = set()
        n_rows = len(df)

        # 1. Timestamp detection
        ts_candidates: list[tuple[int, str]] = []
        for col in df.columns:
            # Integer calendar-year column (GDP/population/flights tables):
            # a time axis, not a metric.
            if _matches_any(col, [r"(^|_)(year|season|年度|年份)($|_)"]) and pd.api.types.is_numeric_dtype(df[col]):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(vals) and vals.between(1000, 2100).mean() > 0.9 and (vals % 1 == 0).all():
                    ts_candidates.append((1, col))  # real date columns outrank bare years
                    continue
            # Unix epoch seconds/ms with a time-like name (Bilibili pubdate,
            # MovieLens timestamp) is a time axis, never a metric.
            if pd.api.types.is_numeric_dtype(df[col]) and _matches_any(col, ROLE_PATTERNS["timestamp"]):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                med = vals.median() if len(vals) else None
                if med is not None and (1e9 <= med <= 2.1e9 or 1e12 <= med <= 2.1e12):
                    ts_candidates.append((2, col))
                    continue
            # Compact YYYYMM / YYYYMMDD integers with a time-like name
            # (NBS 城镇调查失业率 date=202611, SSE 信用交易日期=20261221).
            if _matches_any(col, ROLE_PATTERNS["timestamp"]) and _compact_date_kind(df[col]):
                ts_candidates.append((2, col))
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(vals) >= 20 and (vals % 1 == 0).all():
                    med = vals.median()
                    if (1e9 <= med <= 2.1e9 or 1e12 <= med <= 2.1e12) and vals.nunique() > len(vals) * 0.5:
                        ts_candidates.append((1, col))
                        continue
                # YYYY.M float period with a time-like name (统计时间=2003.12)
                if _matches_any(col, ROLE_PATTERNS["timestamp"]) and len(vals) and vals.between(1900, 2100).mean() > 0.9 and (vals % 1 != 0).mean() > 0.5:
                    _frac = ((vals - vals.astype(int)) * 100).round()
                    _month = _frac.where(_frac.isin([11, 12]), (_frac / 10).round())
                    if _month.between(1, 12).mean() > 0.9:
                        ts_candidates.append((2, col))
                        continue
            if _is_parseable_datetime(df[col]):
                score = 2 if _matches_any(col, ROLE_PATTERNS["timestamp"]) else 1
                ts_candidates.append((score, col))
        if ts_candidates:
            ts_candidates.sort(key=lambda x: -x[0])
            mapping.timestamp = ts_candidates[0][1]
            used_cols.add(mapping.timestamp)
            mapping.confidence_notes["timestamp"] = f"自动识别时间字段 `{mapping.timestamp}`"

        # 2. Group column (A/B test) detection — must check before generic dimensions
        for col in df.columns:
            if col in used_cols:
                continue
            nunique = df[col].nunique(dropna=True)
            if 2 <= nunique <= 3 and _matches_any(col, ROLE_PATTERNS["group_col"]):
                mapping.group_col = col
                used_cols.add(col)
                mapping.confidence_notes["group_col"] = f"自动识别实验分组列 `{col}` ({nunique} 组)"
                break
            if nunique == 2:
                vals = {str(v).lower().strip() for v in df[col].dropna().unique()}
                if vals in ({"control", "treatment"}, {"a", "b"}, {"对照组", "实验组"}, {"base", "exp"}):
                    mapping.group_col = col
                    used_cols.add(col)
                    mapping.confidence_notes["group_col"] = f"按分组取值识别实验列 `{col}`"
                    break

        # 3. Conversion binary column detection, in priority tiers so a
        # generic outcome `y` beats an earlier binary flag like bank
        # marketing's credit-`default` column.
        _conv_tiers = [
            ROLE_PATTERNS["conversion_col"],
            [r"(^|_)(y|target|label|outcome)($|_)"],
            [r"(^|_)(default|is_default)($|_)"],
        ]
        for tier in _conv_tiers:
            if mapping.conversion_col:
                break
            for col in df.columns:
                if col in used_cols:
                    continue
                if _is_binary_series(df[col]) and _matches_any(col, tier):
                    mapping.conversion_col = col
                    used_cols.add(col)
                    mapping.confidence_notes["conversion_col"] = f"自动识别二元转化列 `{col}`"
                    break

        # 4. Order ID & User ID detection
        for col in df.columns:
            if col in used_cols:
                continue
            if _matches_any(col, ROLE_PATTERNS["order_id"]) and df[col].nunique(dropna=True) > min(10, n_rows * 0.2):
                mapping.order_id = col
                used_cols.add(col)
                mapping.confidence_notes["order_id"] = f"自动识别订单号 `{col}`"
                break

        for col in df.columns:
            if col in used_cols:
                continue
            # Count columns like 城市电话用户数 are metrics, not identifiers.
            if re.search(r"(用户数|客户数|会员数|访客数|user_count|customer_count)$", str(col).strip(), flags=re.IGNORECASE):
                continue
            if _matches_any(col, ROLE_PATTERNS["user_id"]) and df[col].nunique(dropna=True) >= 2:
                mapping.user_id = col
                used_cols.add(col)
                mapping.confidence_notes["user_id"] = f"自动识别用户标识 `{col}`"
                break

        # 5. Event / Funnel stage column
        for col in df.columns:
            if col in used_cols:
                continue
            nunique = df[col].nunique(dropna=True)
            if 3 <= nunique <= 15 and _matches_any(col, ROLE_PATTERNS["event_col"]):
                mapping.event_col = col
                used_cols.add(col)
                mapping.funnel_stages = order_funnel_stages(df, col, mapping.user_id, stage_keywords=funnel_stage_keywords)
                mapping.confidence_notes["event_col"] = (
                    f"自动识别行为事件列 `{col}`，链路顺序: {' -> '.join(mapping.funnel_stages)}"
                )
                break

        # 6. Numeric Metric (GMV / Revenue / Value) and Quantity
        numeric_cols = [
            c for c in df.columns
            if c not in used_cols
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and not _is_non_metric(c, df)
        ]
        # Prefer explicit metric name match; strong amount-like names beat
        # generic ones (Olist payment_value over payment_installments).
        _strong = [r"(^|_)(amount|value|revenue|gmv|sales|income|balance|total|rate|score|rating|popularity|close|金额|营收|收入|净值|评分|净流入|净额|流入资金|用电量|调整后|收盘)($|_)"]
        _secondary = [r"(^|_)(open|high|low)($|_)", r"(涨跌|涨跌幅|调整幅度|调整前)"]
        # rank/index are usually counters; only pick them when nothing
        # better exists (NetEase rank vs popularity, Baidu heat index).
        _counter = [r"(^|_)(rank|index|序号)($|_)"]
        # Constant semantic metrics still count (NetEase popularity/score
        # are all 100 in a chart snapshot) but varying columns win ties.
        explicit = [c for c in numeric_cols if _matches_any(c, ROLE_PATTERNS["metric"]) and df[c].nunique(dropna=True) >= 1]
        explicit.sort(key=lambda c: (_matches_any(c, _counter), _matches_any(c, _secondary), not _matches_any(c, [r'(净流入|净额)']), df[c].nunique(dropna=True) <= 2, not _matches_any(c, _strong)))
        if explicit:
            mapping.metric = explicit[0]
            used_cols.add(mapping.metric)
            mapping.confidence_notes["metric"] = f"自动识别核心业务指标 `{mapping.metric}`"

        for col in numeric_cols:
            if col in used_cols:
                continue
            if _matches_any(col, ROLE_PATTERNS["quantity"]):
                mapping.quantity = col
                used_cols.add(col)
                mapping.confidence_notes["quantity"] = f"自动识别数量指标 `{col}`"
                break

        # Fallback 1: Scientific / ML / Survey target or score column (e.g. UCI `num`, `target`, `label`, `score`)
        if mapping.metric is None:
            target_pats = [
                r"(^|_)(target|label|class|outcome|diagnosis|score|rating|grade|num|y|g3)($|_)",
                r"(目标|标签|评分|等级|结果)",
            ]
            for col in reversed(numeric_cols):
                if col not in used_cols and _matches_any(col, target_pats) and df[col].nunique(dropna=True) >= 2:
                    mapping.metric = col
                    used_cols.add(col)
                    mapping.confidence_notes["metric"] = f"自动识别目标/结果评估列 `{col}`"
                    break

        # Fallback 2: continuous non-ID numeric column
        if mapping.metric is None:
            fallback_num = [
                c for c in numeric_cols
                if c not in used_cols
                and df[c].nunique(dropna=True) > 5
                and not c.lower().endswith("id")
            ]
            if fallback_num:
                # Age is a demographic attribute, rarely the analysis target
                # when any other continuous column exists (UCI bank/police).
                fallback_num.sort(key=lambda c: (_matches_any(c, [r"(^|_)(age|rank|index|open|high|low|month)($|_)"]), not _matches_any(c, [r"(^|_)(close|average|mean)($|_)", r"(平均|均值)"])))
                mapping.metric = fallback_num[0]
                used_cols.add(mapping.metric)
                mapping.confidence_notes["metric"] = f"推断数值列 `{mapping.metric}` 为分析主指标"

        # 7. Item / Product column (for Pareto ABC analysis)
        for col in df.columns:
            if col in used_cols:
                continue
            nunique = df[col].nunique(dropna=True)
            # A numeric measure whose name merely contains 商品/产品 (e.g.
            # 新建商品住宅价格指数-环比) is not an item identifier.
            if pd.api.types.is_numeric_dtype(df[col]) and not _matches_any(
                col, [r"(^|_)(item|product|sku|spu|goods)(_id|id)($|_)",
                      r"(^|_)(stock_?code|barcode|isbn|asin)($|_)", r"(商品|产品)(id|编号|编码)"]
            ):
                continue
            # Bare `item` holding a few long descriptive labels (NBS macro
            # indicator names) is a breakdown dimension, not a product.
            if col.strip().lower() == "item" and nunique <= 50:
                continue
            _cap = n_rows if _matches_any(col, [r"(^|_)(item|product|sku|spu|goods)(_id|id)($|_)"]) else max(5000, int(n_rows * 0.6))
            if 4 <= nunique <= _cap and _matches_any(col, ROLE_PATTERNS["item_id"]):
                mapping.item_id = col
                used_cols.add(col)
                mapping.confidence_notes["item_id"] = f"自动识别商品/标的字段 `{col}` ({nunique} 项)"
                break

        # 8. Categorical business dimensions (Region, Channel, Category, Device, Tier...)
        dims: list[str] = []
        for col in df.columns:
            if col in used_cols:
                continue
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
            # Numeric category ids (Taobao category_id) are dimensions even
            # though they end in _id; check before the identifier skip.
            _nuniq_cat = df[col].nunique(dropna=True)
            # Panel entity columns (OWID Entity / World Bank country) are
            # dimensions even with 200+ values; attribution uses them for
            # like-for-like coverage instead of summing across countries.
            if _matches_any(col, [r"^(entity|country|country_name)$", r"^(国家|国家名称|实体)$"]) and 2 <= _nuniq_cat <= 500:
                dims.append(col)
                continue
            if (
                pd.api.types.is_numeric_dtype(df[col])
                and _matches_any(col, [r"(^|_)(category|cat|class|type)(_id|id)?($|_)", r"(类目|分类|类别)(id|编号)?"])
                and 2 <= _nuniq_cat <= 5000
            ):
                dims.append(col)
                continue
            # Free-text / identifier columns are not breakdown dimensions
            # (poll Url/Text, comic ID, fmri subject in real datasets).
            if _matches_any(col, [r"(^|_)(url|text|title|subject|id)($|_)"]):
                continue
            # Unix epoch seconds/ms with a time-like name (Bilibili pubdate,
            # MovieLens timestamp) is a time axis, never a metric.
            if pd.api.types.is_numeric_dtype(df[col]) and _matches_any(col, ROLE_PATTERNS["timestamp"]):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                med = vals.median() if len(vals) else None
                if med is not None and (1e9 <= med <= 2.1e9 or 1e12 <= med <= 2.1e12):
                    ts_candidates.append((2, col))
                    continue
            if _is_parseable_datetime(df[col]):
                continue
            nunique = df[col].nunique(dropna=True)
            if (
                (pd.api.types.is_object_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df[col]))
                and 2 <= nunique <= 50
            ):
                sample = df[col].dropna().astype(str).head(200)
                if len(sample) and sample.str.len().mean() > 60:
                    continue
                dims.append(col)
        _dim_priority = [r"(region|country|channel|category|device|segment|type|status|genre|continent|state|city|地区|渠道|类目|国家)"]
        dims.sort(key=lambda c: (not _matches_any(c, _dim_priority), df[c].nunique(dropna=True)))
        mapping.dimensions = dims[:6]
        if mapping.dimensions:
            mapping.confidence_notes["dimensions"] = f"自动识别拆解维度: {', '.join(mapping.dimensions)}"

        return mapping
