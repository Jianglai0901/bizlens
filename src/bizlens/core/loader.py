"""Resilient multi-format tabular data loader (CSV, Excel, Parquet)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union
import pandas as pd


CSV_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030", "gbk", "latin1")


def load_dataset(
    source: Union[str, Path, BinaryIO, BytesIO],
    filename: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load CSV, Excel, or Parquet into a clean pandas DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, str]
        Loaded DataFrame and resolved dataset display name.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"数据文件不存在: {path}")
        suffix = path.suffix.lower()
        display_name = filename or path.stem
        raw_bytes = path.read_bytes()
    else:
        display_name = Path(filename).stem if filename else "uploaded_dataset"
        suffix = Path(filename).suffix.lower() if filename else ".csv"
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()

    df = _parse_bytes(raw_bytes, suffix)
    df = _clean_columns(df)
    return df, display_name


def _parse_bytes(raw_bytes: bytes, suffix: str) -> pd.DataFrame:
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(BytesIO(raw_bytes))
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(BytesIO(raw_bytes))

    last_err: Exception | None = None
    for enc in CSV_ENCODINGS:
        try:
            return pd.read_csv(BytesIO(raw_bytes), encoding=enc, low_memory=False)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"无法解析 CSV 文件，尝试编码均失败: {last_err}")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    # Drop completely empty rows and unnamed empty columns
    cleaned = cleaned.dropna(how="all")
    drop_cols = [
        c for c in cleaned.columns
        if c.lower().startswith("unnamed:") and cleaned[c].isna().all()
    ]
    if drop_cols:
        cleaned = cleaned.drop(columns=drop_cols)
    return cleaned.reset_index(drop=True)
