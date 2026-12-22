"""Local persistent AI API configuration stored safely outside the Git repository (~/.bizlens/ai_config.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


DEFAULT_AI_CONFIG: dict[str, str] = {
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-chat",
    "api_key": "",
    "context": "",
}


def get_ai_config_path(custom_path: Optional[Path] = None) -> Path:
    """Return local user config path outside the repo so API keys are never pushed to GitHub."""
    if custom_path is not None:
        return Path(custom_path)
    return Path.home() / ".bizlens" / "ai_config.json"


def has_saved_ai_config(custom_path: Optional[Path] = None) -> bool:
    p = get_ai_config_path(custom_path)
    return p.exists() and p.is_file()


def load_ai_config(custom_path: Optional[Path] = None) -> dict[str, str]:
    """Load saved AI settings from disk, falling back cleanly to defaults."""
    cfg = dict(DEFAULT_AI_CONFIG)
    p = get_ai_config_path(custom_path)
    if not p.exists():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k in DEFAULT_AI_CONFIG:
                if k in raw and isinstance(raw[k], str):
                    cfg[k] = raw[k]
    except Exception:  # noqa: BLE001
        pass
    return cfg


def save_ai_config(
    base_url: str,
    model: str,
    api_key: str,
    context: str = "",
    custom_path: Optional[Path] = None,
) -> Path:
    """Persist AI configuration locally to disk."""
    p = get_ai_config_path(custom_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": base_url.strip(),
        "model": model.strip(),
        "api_key": api_key.strip(),
        "context": context.strip(),
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def delete_ai_config(custom_path: Optional[Path] = None) -> bool:
    """Delete locally saved AI configuration file if present."""
    p = get_ai_config_path(custom_path)
    if p.exists():
        p.unlink()
        return True
    return False
