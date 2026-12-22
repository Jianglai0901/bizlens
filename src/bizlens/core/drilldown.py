"""Drill-down filtering: slice the table before re-running analysis.

Pure functions so the filtering semantics are unit-testable without
Streamlit. The UI collects selections; this module applies them.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence
import pandas as pd


def apply_drilldown_filters(
    df: pd.DataFrame,
    value_filters: Optional[Mapping[str, Sequence[object]]] = None,
    date_col: Optional[str] = None,
    date_start: Optional[object] = None,
    date_end: Optional[object] = None,
) -> pd.DataFrame:
    """Return the subset of ``df`` matching all drill-down selections.

    - ``value_filters``: column -> allowed values. Empty selection means
      "no restriction" for that column (matches multiselect UX).
    - Date bounds are inclusive on both ends; unparseable dates are dropped
      only when a bound is set.
    """
    out = df
    for col, allowed in (value_filters or {}).items():
        if col not in out.columns or not allowed:
            continue
        out = out[out[col].isin(list(allowed))]
    if date_col and date_col in out.columns and (date_start is not None or date_end is not None):
        parsed = pd.to_datetime(out[date_col], errors="coerce")
        mask = parsed.notna()
        if date_start is not None:
            mask &= parsed >= pd.Timestamp(date_start)
        if date_end is not None:
            # Inclusive end: include the whole end day.
            mask &= parsed < pd.Timestamp(date_end) + pd.Timedelta(days=1)
        out = out[mask]
    return out.reset_index(drop=True)
