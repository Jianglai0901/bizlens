"""Date parsing that does not silently swap day and month.

``pd.to_datetime`` defaults to month-first for ambiguous slash dates, so a
European ``03/11/2026`` (3 Nov) becomes 11 Mar and monthly attribution
invents a fake crash. When any first component exceeds 12 the column must
be day-first; detect that from the data instead of guessing.
"""

from __future__ import annotations

import re
import pandas as pd

_SLASH = re.compile(r"^\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})")


def parse_datetime_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        _v = vals.dropna()
        # YYYY.M float periods (全社会用电量 统计时间=2003.12): fractional
        # part is the month (.1 ambiguous Jan/Oct as float; read as Jan).
        if len(_v) and _v.between(1900, 2100).mean() > 0.9 and (_v % 1 != 0).mean() > 0.5:
            _frac = ((_v - _v.astype(int)) * 100).round()
            _month = _frac.where(_frac.isin([11, 12]), (_frac / 10).round())  # .11/.12=Nov/Dec, .1-.9=Jan-Sep
            if _month.between(1, 12).mean() > 0.9:
                text = _v.astype(int).astype(str) + "-" + _month.astype(int).astype(str).str.zfill(2) + "-01"
                return pd.Series(pd.to_datetime(text, errors="coerce"), index=_v.index).reindex(series.index)
        # Integer calendar years are a yearly time axis; pd.to_datetime
        # would read them as nanoseconds since epoch.
        if len(_v) and (_v % 1 == 0).all() and _v.between(1000, 2100).mean() > 0.9:
            return pd.to_datetime(vals.astype("Int64").astype(str) + "-01-01", errors="coerce")
        # Compact YYYYMM / YYYYMMDD integers (NBS date=202611, SSE 20261221).
        if len(_v) and (_v == _v.astype("int64")).all():
            text = vals.astype("Int64").astype(str)
            if text.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])").mean() > 0.9:
                return pd.to_datetime(text, format="%Y%m%d", errors="coerce")
            if text.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])").mean() > 0.9:
                return pd.to_datetime(text + "01", format="%Y%m%d", errors="coerce")
        med = vals.median()
        if pd.notna(med) and 1e9 <= med <= 2.1e9:
            return pd.to_datetime(vals, unit="s", errors="coerce")
        if pd.notna(med) and 1e12 <= med <= 2.1e12:
            return pd.to_datetime(vals, unit="ms", errors="coerce")
    # Chinese statistical periods (国家统计局 via AKShare): "2026年11月份",
    # "2026年第1-3季度", "2026年11月" are not parseable by pd.to_datetime,
    # so macro tables lost their time axis entirely.
    if not pd.api.types.is_numeric_dtype(series):
        text = series.astype(str)
        sample_txt = text.dropna().head(200)
        if sample_txt.str.contains(r"\d{4}年\d{1,2}月", regex=True).mean() > 0.8:
            norm = text.str.extract(r"(\d{4})年(\d{1,2})月")
            return pd.to_datetime(norm[0] + "-" + norm[1].str.zfill(2) + "-01", errors="coerce")
        if sample_txt.str.contains(r"\d{4}年第?\d", regex=True).mean() > 0.8:
            norm = text.str.extract(r"(\d{4})年第?(\d)")
            month = ((pd.to_numeric(norm[1], errors="coerce") - 1) * 3 + 1)
            return pd.to_datetime(
                norm[0] + "-" + month.astype("Int64").astype(str).str.zfill(2) + "-01",
                errors="coerce",
            )
    # Compact YYYYMM / YYYYMMDD as strings.
    _txt = series.dropna().astype(str).str.strip()
    if len(_txt) and _txt.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])").mean() > 0.9:
        return pd.to_datetime(_txt, format="%Y%m%d", errors="coerce")
    if len(_txt) and _txt.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])").mean() > 0.9:
        return pd.to_datetime(_txt + "01", format="%Y%m%d", errors="coerce")
    if len(_txt) and _txt.str.fullmatch(r"(19|20)\d{2}\.(1[0-2]|[1-9])").mean() > 0.9:
        _parts = _txt.str.extract(r"(\d{4})\.(\d{1,2})")
        return pd.Series(
            pd.to_datetime(_parts[0] + "-" + _parts[1].str.zfill(2) + "-01", errors="coerce"),
            index=_parts.index,
        ).reindex(series.index)
    sample = series.dropna().astype(str).unique()[:5000]
    first_gt12 = second_gt12 = 0
    for value in sample:
        m = _SLASH.match(value)
        if m:
            if int(m.group(1)) > 12:
                first_gt12 += 1
            if int(m.group(2)) > 12:
                second_gt12 += 1
    dayfirst = first_gt12 > 0 and second_gt12 == 0
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=dayfirst)


def safe_span_days(series: pd.Series) -> int:
    """(max-min).days without overflowing pandas Timedelta (~292 years).

    OWID life-expectancy starts in 1543; subtracting Timestamps 345 years
    apart raises OutOfBoundsDatetime and crashed the whole report.
    """
    s = pd.to_datetime(series, errors="coerce").dropna()
    if s.empty:
        return 0
    lo, hi = s.min(), s.max()
    try:
        return int((hi - lo).days)
    except Exception:
        return int((hi.year - lo.year) * 365 + (hi.dayofyear - lo.dayofyear))
