"""Lightweight bilingual (Simplified Chinese / English) internationalization helper."""

from __future__ import annotations

from typing import Literal

Lang = Literal["zh", "en"]


def tr(lang: str, zh: str, en: str) -> str:
    """Return English string when lang == 'en', otherwise Simplified Chinese."""
    return en if lang == "en" else zh
