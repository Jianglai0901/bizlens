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
