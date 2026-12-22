"""Time-series anomaly detection: rolling median + MAD (robust z-score).

Deliberately conservative: a point is flagged only when it deviates from
the rolling median of its recent history by at least ``z_threshold``
robust sigmas AND at least ``min_deviation`` relative to that median.
Short series (<8 points) are never judged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_anomalies(
    series: pd.Series,
    window: int = 8,
    min_history: int = 5,
    z_threshold: float = 3.5,
    min_deviation: float = 0.25,
) -> list[dict]:
    """Return anomaly dicts: period, actual, expected, deviation_pct, z."""
    values = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    labels = [str(x) for x in series.index]
    if len(values) < 8:
        return []
    anomalies: list[dict] = []
    for i in range(len(values)):
        history = values[max(0, i - window) : i]
        if len(history) < min_history:
            continue
        expected = float(np.median(history))
        mad = float(np.median(np.abs(history - expected)))
        sigma = 1.4826 * mad
        if sigma <= 0 or expected == 0:
            continue
        # Near-zero baseline (coverage-change artefacts in panel sums)
        # makes deviation % explode to billions; not a real signal.
        scale = float(np.median(np.abs(values))) or 0.0
        if scale > 0 and abs(expected) < 0.05 * scale:
            continue
        z = (values[i] - expected) / sigma
        deviation = (values[i] - expected) / abs(expected)
        if abs(z) >= z_threshold and min_deviation <= abs(deviation) <= 10.0:
            anomalies.append(
                {
                    "period": labels[i],
                    "actual": round(float(values[i]), 2),
                    "expected": round(expected, 2),
                    "deviation_pct": round(deviation * 100.0, 2),
                    "z": round(float(z), 2),
                }
            )
    return anomalies
