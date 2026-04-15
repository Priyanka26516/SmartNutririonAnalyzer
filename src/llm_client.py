# src/llm_client.py
"""
LLM client for nutrition features: nutrient prediction, illness recommendations,
improvement areas, optional meal plan summary.
Gemini: uses Generative Language API REST (v1beta generateContent + X-goog-api-key), not the deprecated SDK model paths.
OpenAI: uses the OpenAI Python client when an OpenAI key is set from the UI.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from src.api_key_store import (
    get_gemini_api_key,
    get_openai_api_key,
    has_llm_credentials,
    set_llm_api_keys,
)

# Backwards compatibility: `from src.llm_client import set_llm_api_keys`
__all__ = [
    "call_llm",
    "set_llm_api_keys",
    "has_llm_credentials",
]


def _use_gemini():
    """Prefer Gemini when a Gemini key is set from the UI."""
    return bool(get_gemini_api_key())


def _gemini_rest_generate(api_key: str, model_id: str, payload: dict, timeout: int = 60):
    """
    POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
    Header: X-goog-api-key (same as curl / official REST docs).
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _response_text_from_gemini_json(body: dict) -> str | None:
    candidates = body.get("candidates") or []
    if not candidates:
        return None
    parts = (candidates[0].get("content") or {}).get("parts") or []
    if not parts:
        return None
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip() or None


def _call_gemini(system_prompt: str, user_prompt: str, json_mode: bool = False):
    """Call Gemini via REST. Returns parsed dict if json_mode and valid JSON; else str; None on error."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    model_id = (config.GEMINI_MODEL or "gemini-flash-latest").strip()
    if model_id.startswith("models/"):
        model_id = model_id[len("models/") :]

    sys_text = system_prompt
    if json_mode:
        sys_text = system_prompt + " Respond with valid JSON only, no markdown or code fences."
    user_text = user_prompt
    if json_mode and "JSON" not in user_prompt.upper():
        user_text = user_prompt + "\n\nRespond with valid JSON only."

    payload = {
        "systemInstruction": {"parts": [{"text": sys_text}]},
        "contents": [{"parts": [{"text": user_text}]}],
    }
    if json_mode:
        payload["generationConfig"] = {"responseMimeType": "application/json"}

    try:
        raw = _gemini_rest_generate(api_key, model_id, payload)
    except urllib.error.HTTPError as e:
        try:
            e.read()
        except Exception:
            pass
        # Fallback: some models reject systemInstruction; retry single combined user turn
        try:
            combined = f"{sys_text}\n\n{user_text}"
            payload2 = {
                "contents": [{"parts": [{"text": combined}]}],
            }
            if json_mode:
                payload2["generationConfig"] = {"responseMimeType": "application/json"}
            raw = _gemini_rest_generate(api_key, model_id, payload2)
        except Exception:
            return None
    except Exception:
        return None

    content = _response_text_from_gemini_json(raw)
    if not content:
        return None
    if json_mode:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    return None
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return None
    return content


def _get_openai_client():
    """Return OpenAI client; None if no API key from UI."""
    api_key = get_openai_api_key()
    if not api_key:
        return None
    try:
        from openai import OpenAI
        kwargs = {"api_key": api_key}
        if config.LLM_BASE_URL:
            kwargs["base_url"] = config.LLM_BASE_URL
        return OpenAI(**kwargs)
    except Exception:
        return None


def call_llm(system_prompt: str, user_prompt: str, json_mode: bool = False, timeout: int = 30):
    """
    Call LLM (Gemini REST if a Gemini key is set in the UI, else OpenAI if an OpenAI key is set).
    Returns parsed dict if json_mode=True and response is valid JSON; else raw string.
    Returns None on missing key, error, or timeout so callers can fall back.
    """
    if not has_llm_credentials():
        return None
    if _use_gemini():
        return _call_gemini(system_prompt, user_prompt, json_mode)
    client = _get_openai_client()
    if client is None:
        return None
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs = {
            "model": config.LLM_MODEL,
            "messages": messages,
            "timeout": timeout,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
        content = (response.choices[0].message.content or "").strip()
        if not content:
            return None
        if json_mode:
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
                if match:
                    return json.loads(match.group(1).strip())
                return json.loads(content)
        return content
    except Exception:
        return None
