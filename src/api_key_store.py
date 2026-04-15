"""Holds LLM API keys set from the Streamlit UI (no env / config). Imported by llm_client and the app."""
_ui_gemini_key = None
_ui_openai_key = None


def set_llm_api_keys(gemini=None, openai=None):
    global _ui_gemini_key, _ui_openai_key
    _ui_gemini_key = (gemini or "").strip() or None
    _ui_openai_key = (openai or "").strip() or None


def has_llm_credentials():
    return bool(_ui_gemini_key or _ui_openai_key)


def get_gemini_api_key():
    return _ui_gemini_key


def get_openai_api_key():
    return _ui_openai_key
