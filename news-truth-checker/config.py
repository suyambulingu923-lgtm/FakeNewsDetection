"""
config.py — Application Configuration
API Priority: Gemini (PRIMARY) --> Groq (SECONDARY / FALLBACK)

Environment variables are loaded from .env file.
"""
import os
from dotenv import load_dotenv

dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)


class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev_secret_key_2026')

    # ── PRIMARY: Gemini API ────────────────────────────────────────────────────
    # Always tried first. Falls back to Groq on any failure.
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '').strip()
    GEMINI_MODEL   = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite').strip()
    GEMINI_API_URL = 'https://generativelanguage.googleapis.com/v1beta/models'

    # ── SECONDARY / FALLBACK: Groq API ────────────────────────────────────────
    # Only used when Gemini fails, times out, or rate-limits.
    GROQ_API_KEY = os.getenv('GROQ_API_KEY', '').strip()
    GROQ_API_URL = os.getenv('GROQ_API_URL', 'https://api.groq.com/openai/v1/chat/completions').strip()
    GROQ_MODEL   = os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b').strip()

    # Relevance threshold (0.0 – 1.0)
    MATCH_THRESHOLD = float(os.getenv('MATCH_THRESHOLD', 0.60))

    # Trusted news publisher domains
    TRUSTED_DOMAINS = [
        "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
        "theguardian.com", "cnn.com", "nytimes.com", "washingtonpost.com",
        "aljazeera.com", "bloomberg.com", "wsj.com", "npr.org",
        "afp.com", "time.com", "nbcnews.com", "cbsnews.com",
        "abcnews.go.com", "politico.com", "thehill.com", "axios.com",
        "techcrunch.com", "arstechnica.com", "wired.com",
        "hindustantimes.com", "ndtv.com", "thehindu.com", "timesofindia.indiatimes.com"
    ]
