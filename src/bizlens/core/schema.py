"""Smart Schema Mapper: Automatic semantic role detection for arbitrary business datasets."""

from __future__ import annotations

import re
from typing import Optional
import numpy as np
import pandas as pd

from bizlens.core.models import SchemaMapping


ROLE_PATTERNS: dict[str, list[str]] = {
    "timestamp": [
        r"(^|_)(date|time|dt|ts|timestamp|created|updated|day|month)($|_)",
        r"(日期|时间|下单时间|注册时间|发生时间|支付时间|月份)",
    ],
    "user_id": [
        r"(^|_)(user|uid|customer|client|buyer|member|account|visitor)(_id|id)?($|_)",
        r"(用户|买家|客户|会员|访客)(id|编号|号)?",
    ],
    "order_id": [
        r"(^|_)(order|trade|txn|transaction|invoice|bill)(_id|id|_no|no)?($|_)",
        r"(订单|流水|交易)(id|编号|号)?",
    ],
    "metric": [
        r"(^|_)(gmv|amount|pay_amount|revenue|sales|price|payment|cost|spend|value|money|total|fee|charges|charge|fare)($|_)",
        r"(金额|实付|营收|销售额|成交额|总价|客单|付费|花费|收入)",
    ],
    "quantity": [
        r"(^|_)(qty|quantity|item_count|units)($|_)",
        r"(数量|件数|销量|购买数)",
    ],
    "item_id": [
        r"(^|_)(product|item|sku|spu|goods)(_id|_name|name|id)?($|_)",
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
    col_low = re.sub(r"[\s\-]+", "_", col_low.lower())
    return any(re.search(pat, col_low, flags=re.IGNORECASE) for pat in patterns)


def _is_parseable_datetime(series: pd.Series, sample_size: int = 200) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    sample = non_null.head(sample_size)
    # Reject pure numbers disguised as strings unless formatted like YYYYMMDD
    if sample.str.fullmatch(r"\d+(\.\d+)?").mean() > 0.8:
        if not sample.str.fullmatch(r"20\d{6}").mean() > 0.8:
            return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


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


def order_funnel_stages(df: pd.DataFrame, event_col: str, user_col: Optional[str] = None) -> list[str]:
    """Order funnel stages using semantic progression first, falling back to user reach descending."""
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
        for rank, keywords in FUNNEL_STAGE_RANK:
            if any(kw in s_low for kw in keywords):
                matched_rank = rank
                break
        # Primary: matched semantic rank (if most stages match), Secondary: descending volume
        return (matched_rank, -float(counts.get(stage_name, 0)))

    matched_count = sum(1 for st in stages if stage_sort_key(st)[0] < 99)
    if matched_count >= max(2, len(stages) // 2):
        return sorted(stages, key=stage_sort_key)
    # Pure data-driven fallback: descending reach
    return sorted(stages, key=lambda st: -float(counts.get(st, 0)))


class SmartSchemaMapper:
    """Heuristic + statistical column role detector."""

    @classmethod
    def infer(cls, df: pd.DataFrame) -> SchemaMapping:
        mapping = SchemaMapping()
        if df.empty:
            return mapping

        used_cols: set[str] = set()
        n_rows = len(df)

        # 1. Timestamp detection
        ts_candidates: list[tuple[int, str]] = []
        for col in df.columns:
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

        # 3. Conversion binary column detection
        for col in df.columns:
            if col in used_cols:
                continue
            if _matches_any(col, ROLE_PATTERNS["conversion_col"]) and _is_binary_series(df[col]):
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
                mapping.funnel_stages = order_funnel_stages(df, col, mapping.user_id)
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
        ]
        # Prefer explicit metric name match
        for col in numeric_cols:
            if _matches_any(col, ROLE_PATTERNS["metric"]):
                mapping.metric = col
                used_cols.add(col)
                mapping.confidence_notes["metric"] = f"自动识别核心业务指标 `{col}`"
                break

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
                r"(^|_)(target|label|class|outcome|diagnosis|score|rating|num|y)($|_)",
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
                mapping.metric = fallback_num[0]
                used_cols.add(mapping.metric)
                mapping.confidence_notes["metric"] = f"推断数值列 `{mapping.metric}` 为分析主指标"

        # 7. Item / Product column (for Pareto ABC analysis)
        for col in df.columns:
            if col in used_cols:
                continue
            nunique = df[col].nunique(dropna=True)
            if 4 <= nunique <= max(5000, int(n_rows * 0.6)) and _matches_any(col, ROLE_PATTERNS["item_id"]):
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
            nunique = df[col].nunique(dropna=True)
            if (
                (pd.api.types.is_object_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df[col]))
                and 2 <= nunique <= 25
            ):
                dims.append(col)
        mapping.dimensions = dims[:6]
        if mapping.dimensions:
            mapping.confidence_notes["dimensions"] = f"自动识别拆解维度: {', '.join(mapping.dimensions)}"

        return mapping
