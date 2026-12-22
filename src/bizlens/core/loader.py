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

    if not raw_bytes.strip():
        raise ValueError(f"文件为空（0 字节或只有空白）: {display_name}，请确认选对了文件")
    df = _parse_bytes(raw_bytes, suffix)
    df = _clean_columns(df)
    if df.shape[1] == 0:
        raise ValueError(f"未解析出任何数据列: {display_name}，请确认文件是标准表格")
    if len(df) == 0:
        raise ValueError(f"文件只有表头、没有数据行: {display_name}，无可分析的数据")
    return df, display_name


def _parse_bytes(raw_bytes: bytes, suffix: str) -> pd.DataFrame:
    if suffix in (".parquet", ".pq"):
        try:
            return pd.read_parquet(BytesIO(raw_bytes))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Parquet 文件损坏或格式不正确，无法解析: {exc}") from exc
    if suffix in (".xlsx", ".xls"):
        try:
            return pd.read_excel(BytesIO(raw_bytes))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Excel 文件损坏或格式不正确（常见于把 .csv 改后缀成 .xlsx），无法解析: {exc}"
            ) from exc

    # Delimiter sniffing: European Excel exports use ';', some tools use
    # tabs/pipes.  Parsing those as comma yields one useless column.
    sep = ","
    try:
        head = raw_bytes[:8192].decode("utf-8", errors="ignore")
        first = next((ln for ln in head.splitlines() if ln.strip()), "")
        counts = {d: first.count(d) for d in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        if counts[best] > 0:
            sep = best
    except Exception:  # noqa: BLE001
        pass
    last_err: Exception | None = None
    for enc in CSV_ENCODINGS:
        try:
            return pd.read_csv(BytesIO(raw_bytes), encoding=enc, sep=sep, low_memory=False)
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
