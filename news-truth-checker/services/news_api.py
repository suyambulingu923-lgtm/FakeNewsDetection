"""
services/news_api.py
====================
Central API client for all AI inference calls.

API Priority:
  1. PRIMARY  → Gemini  (gemini-3.8-flash)   — tried first on every request
  2. FALLBACK → Groq    (openai/gpt-oss-120b) — used automatically if Gemini fails

Fallback triggers:
  - Gemini HTTP error (4xx / 5xx)
  - Gemini timeout (>30 s)
  - Gemini rate-limit (429)
  - Gemini key missing / invalid
  - Any unexpected exception from Gemini

All external HTTP calls are made here — nowhere else in the app.
"""

import json
import requests
from config import Config


# ─────────────────────────────────────────────────────────────────
#  GEMINI CLIENT  (PRIMARY)
# ─────────────────────────────────────────────────────────────────

def _call_gemini_raw(messages: list[dict], temperature: float, max_tokens: int) -> str:
    """
    Send a request to Gemini generateContent API.
    Converts OpenAI-style [{role, content}] messages into Gemini format.
    Returns the plain-text response from the model.

    Raises:
        ValueError       — bad request or key not configured
        PermissionError  — invalid API key / access denied (403)
        RuntimeError     — rate limit (429) or any other HTTP error
    """
    if not Config.GEMINI_API_KEY:
        raise ValueError("Gemini API key is not configured. Set GEMINI_API_KEY in .env")

    # Convert messages: system → prepend to first user turn; assistant → "model"
    contents = []
    system_text = ""
    for msg in messages:
        role    = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            system_text = content
        elif role == "user":
            full_text = f"{system_text}\n\n{content}".strip() if system_text else content
            contents.append({"role": "user", "parts": [{"text": full_text}]})
            system_text = ""  # only prepend system prompt to the first user turn
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": content}]})

    url = (
        f"{Config.GEMINI_API_URL}/{Config.GEMINI_MODEL}"
        f":generateContent?key={Config.GEMINI_API_KEY}"
    )
    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=30)
    except requests.Timeout:
        raise RuntimeError("Gemini: Request timed out after 30 s.")
    except requests.ConnectionError as e:
        raise RuntimeError(f"Gemini: Connection error — {e}")

    if resp.status_code == 400:
        raise ValueError(f"Gemini: Bad request — {resp.text[:300]}")
    if resp.status_code == 403:
        raise PermissionError("Gemini: Invalid API key or access denied (403).")
    if resp.status_code == 429:
        raise RuntimeError("Gemini: Rate limit reached (429).")
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Gemini: Unexpected response structure — {e}. Response: {data}")


# ─────────────────────────────────────────────────────────────────
#  GROQ CLIENT  (SECONDARY / FALLBACK)
# ─────────────────────────────────────────────────────────────────

def _call_groq_raw(messages: list[dict], temperature: float, max_tokens: int) -> str:
    """
    Send a request to the Groq OpenAI-compatible chat completions API.
    Used only when Gemini (primary) fails.
    Returns the plain-text response from the model.

    Raises:
        PermissionError  — invalid API key (401)
        RuntimeError     — rate limit (429) or any other HTTP error
    """
    if not Config.GROQ_API_KEY:
        raise ValueError("Groq API key is not configured. Set GROQ_API_KEY in .env")

    headers = {
        "Authorization": f"Bearer {Config.GROQ_API_KEY}",
        "Content-Type": "application/json",
        "User-Agent": "NewsTruthChecker/2.0",
    }
    payload = {
        "model": Config.GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        resp = requests.post(Config.GROQ_API_URL, headers=headers, json=payload, timeout=30)
    except requests.Timeout:
        raise RuntimeError("Groq: Request timed out after 30 s.")
    except requests.ConnectionError as e:
        raise RuntimeError(f"Groq: Connection error — {e}")

    if resp.status_code == 401:
        raise PermissionError("Groq: Invalid API key (401).")
    if resp.status_code == 429:
        raise RuntimeError("Groq: Rate limit reached (429).")
    if resp.status_code != 200:
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")

    try:
        return resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Groq: Unexpected response structure — {e}")


# ─────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    """Strip markdown ```json … ``` code fences, if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    return cleaned


# ─────────────────────────────────────────────────────────────────
#  PUBLIC API  —  Gemini PRIMARY → Groq FALLBACK
# ─────────────────────────────────────────────────────────────────

def call_api(messages: list[dict], temperature: float = 0.1, max_tokens: int = 1024) -> str:
    """
    Main entry point for all AI inference calls.

    Pipeline:
        1. Try Gemini (PRIMARY).  If successful → return Gemini response.
        2. If Gemini fails for ANY reason → log warning, try Groq (FALLBACK).
        3. If Groq also fails → raise RuntimeError with details from both APIs.
        4. If neither API key is configured → raise ValueError.

    Returns:
        str — plain-text model response from whichever API succeeded.

    Raises:
        ValueError    — no API keys configured at all
        RuntimeError  — both APIs failed (message includes reasons)
    """
    gemini_error: Exception | None = None
    groq_error: Exception | None = None

    # ── Step 1: Gemini (PRIMARY) ──────────────────────────────────
    if Config.GEMINI_API_KEY:
        try:
            result = _call_gemini_raw(messages, temperature, max_tokens)
            return result  # SUCCESS — return immediately
        except Exception as exc:
            gemini_error = exc
            print(
                f"[WARN] Gemini (primary) failed "
                f"({type(exc).__name__}: {exc}). "
                f"Falling back to Groq..."
            )
    else:
        print("[WARN] GEMINI_API_KEY not set — skipping Gemini, trying Groq directly.")

    # ── Step 2: Groq (FALLBACK) ───────────────────────────────────
    if Config.GROQ_API_KEY:
        try:
            result = _call_groq_raw(messages, temperature, max_tokens)
            return result  # SUCCESS via fallback
        except Exception as exc:
            groq_error = exc
            print(f"[ERROR] Groq (fallback) also failed: {type(exc).__name__}: {exc}")
    else:
        print("[WARN] GROQ_API_KEY not set — no fallback available.")

    # ── Step 3: Both failed ───────────────────────────────────────
    if gemini_error and groq_error:
        raise RuntimeError(
            f"Both APIs failed. "
            f"Gemini error: {gemini_error} | "
            f"Groq error: {groq_error}"
        )
    if groq_error:
        raise RuntimeError(f"Groq API failed (Gemini key not configured): {groq_error}")
    if gemini_error:
        raise RuntimeError(f"Gemini API failed (Groq key not configured): {gemini_error}")

    raise ValueError(
        "No AI API keys are configured. "
        "Set GEMINI_API_KEY (primary) and/or GROQ_API_KEY (fallback) in .env"
    )


def call_api_json(messages: list[dict], temperature: float = 0.1, max_tokens: int = 1024) -> dict:
    """
    Like call_api() but automatically parses the response as JSON.
    Strips markdown code fences before parsing.

    Returns:
        dict — parsed JSON response.

    Raises:
        json.JSONDecodeError — if model returned non-JSON text.
        (All call_api exceptions propagate unchanged.)
    """
    raw = call_api(messages, temperature=temperature, max_tokens=max_tokens)
    cleaned = _strip_fences(raw)
    return json.loads(cleaned)


# ─────────────────────────────────────────────────────────────────
#  BACKWARD-COMPATIBLE ALIASES
#  (source_search.py / source_validator.py use call_groq_json;
#   these aliases route them through the Gemini→Groq pipeline)
# ─────────────────────────────────────────────────────────────────
call_groq        = call_api
call_groq_json   = call_api_json
call_gemini      = call_api
call_gemini_json = call_api_json
