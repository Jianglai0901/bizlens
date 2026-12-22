"""Unit tests for SmartSchemaMapper and multi-encoding data loader."""

from __future__ import annotations

from io import BytesIO
import pandas as pd

from bizlens.core.loader import load_dataset
from bizlens.core.schema import SmartSchemaMapper, order_funnel_stages


def test_chinese_column_schema_inference() -> None:
    df = pd.DataFrame(
        {
            "订单号": [f"O{i}" for i in range(30)],
            "买家ID": [f"U{i % 10}" for i in range(30)],
            "下单时间": pd.date_range("2026-01-01", periods=30, freq="D").astype(str),
            "实付金额": [100.0 + i * 5 for i in range(30)],
            "商品名称": [f"商品_{i % 6}" for i in range(30)],
            "所属地区": ["华东", "华南", "华北"] * 10,
        }
    )
    schema = SmartSchemaMapper.infer(df)
    assert schema.order_id == "订单号"
    assert schema.user_id == "买家ID"
    assert schema.timestamp == "下单时间"
    assert schema.metric == "实付金额"
    assert schema.item_id == "商品名称"
    assert "所属地区" in schema.dimensions


def test_gbk_encoded_csv_loader() -> None:
    raw_df = pd.DataFrame({"用户ID": ["U1", "U2"], "实付金额": [88.5, 199.0], "渠道": ["抖音", "小红书"]})
    gbk_bytes = raw_df.to_csv(index=False).encode("gbk")
    loaded_df, name = load_dataset(BytesIO(gbk_bytes), filename="电商测试表.csv")
    assert name == "电商测试表"
    assert len(loaded_df) == 2
    assert list(loaded_df.columns) == ["用户ID", "实付金额", "渠道"]


def test_funnel_stage_semantic_ordering() -> None:
    df = pd.DataFrame(
        {
            "uid": ["u1", "u1", "u1", "u2", "u2", "u3"],
            "event": ["完成支付", "首页浏览", "加入购物车", "首页浏览", "加入购物车", "首页浏览"],
        }
    )
    ordered = order_funnel_stages(df, "event", "uid")
    assert ordered == ["首页浏览", "加入购物车", "完成支付"]
