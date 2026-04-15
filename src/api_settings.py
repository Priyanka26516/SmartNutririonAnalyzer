"""Load/save LLM API keys from a local file (set from the Streamlit UI only)."""
import json
import os

import config

SETTINGS_PATH = os.path.join(config.DATA_DIR, "api_settings.json")


def load_api_settings():
    """Return dict with keys 'gemini', 'openai' (strings, may be empty)."""
    if not os.path.exists(SETTINGS_PATH):
        return {"gemini": "", "openai": ""}
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "gemini": (data.get("gemini") or "").strip(),
            "openai": (data.get("openai") or "").strip(),
        }
    except Exception:
        return {"gemini": "", "openai": ""}


def save_api_settings(gemini: str, openai: str):
    """Persist keys to disk (local machine only)."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"gemini": (gemini or "").strip(), "openai": (openai or "").strip()},
            f,
            indent=0,
        )
