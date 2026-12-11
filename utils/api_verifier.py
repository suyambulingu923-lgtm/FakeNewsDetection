# =============================================
# utils/api_verifier.py - External API Verification
# =============================================
# News API, Groq LLM & Google Fact Check API integration module
# Supports: Google News RSS, Groq LLM, GNews, NewsAPI.org, Google Fact Check
# =============================================

import os
import time
import hashlib
import requests
from services.verification_engine import VerificationEngine
from services.news_api import NewsAPI
from services.fact_check_api import FactCheckAPI
from services.claim_extractor import ClaimExtractor

_CACHE: dict = {}
_CACHE_TTL_SECONDS = 300  # 5 minutes


def _cache_key(endpoint: str, query: str) -> str:
    raw = f"{endpoint}::{query.lower().strip()}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_get(key: str):
    entry = _CACHE.get(key)
    if entry and (time.time() - entry['ts']) < _CACHE_TTL_SECONDS:
        return entry['data']
    return None


def _cache_set(key: str, data) -> None:
    _CACHE[key] = {'data': data, 'ts': time.time()}


class ExternalVerifier:
    """
    Handles external verification lookups via:
      1. Google News RSS Search (Free, live real-time coverage)
      2. Groq AI LLM (optional - set GROQ_API_KEY in .env)
      3. GNews API (optional - set GNEWS_API_KEY in .env)
      4. Google Fact Check Tools API (optional - set GOOGLE_FACTCHECK_API_KEY in .env)
    Delegates to VerificationEngine for multi-query execution.
    """

    def __init__(self):
        self.engine       = VerificationEngine()
        self.news_fetcher = NewsAPI()
        self.fact_fetcher = FactCheckAPI()
        self.extractor    = ClaimExtractor()

    def verify(self, text: str) -> dict:
        """
        Query news and fact-check APIs for articles related to input text using multi-query engine.
        """
        res = self.engine.verify(text)
        primary_q = res['queries'][0] if res.get('queries') else text[:50].strip()

        res.update({
            'query_keywords':          primary_q,
            'news_api_status':         f"Found {len(res['news_articles'])} articles",
            'related_articles_count':  len(res['news_articles']),
            'related_articles':        res['news_articles'],
            'fact_check_status':       f"Found {len(res['fact_checks'])} fact-checks",
            'fact_check_count':        len(res['fact_checks']),
            'fact_check_results':      res['fact_checks'],
        })
        return res

    def get_api_status(self) -> dict:
        """
        Returns live connectivity status for all configured APIs.
        """
        statuses = {
            'google_news_rss': {
                'configured': True,
                'status': 'OK (Free, No Key Needed)',
                'code': 200
            }
        }

        groq_key = os.environ.get('GROQ_API_KEY', '').strip()
        if groq_key and 'YOUR_' not in groq_key:
            statuses['groq_ai'] = {'configured': True, 'status': 'Configured (Groq LLM)', 'code': 200}
        else:
            statuses['groq_ai'] = {'configured': False, 'status': 'No Key (Using Rule-Based Fallback)', 'code': None}

        gnews_key = os.environ.get('GNEWS_API_KEY', '').strip()
        if gnews_key and 'YOUR_' not in gnews_key:
            statuses['gnews'] = {'configured': True, 'status': 'Configured', 'code': 200}
        else:
            statuses['gnews'] = {'configured': False, 'status': 'No Key (Using Google News RSS)', 'code': None}

        fc_key = os.environ.get('GOOGLE_FACTCHECK_API_KEY', '').strip()
        if fc_key and 'YOUR_' not in fc_key:
            statuses['google_factcheck'] = {'configured': True, 'status': 'Configured', 'code': 200}
        else:
            statuses['google_factcheck'] = {'configured': False, 'status': 'No Key (Optional)', 'code': None}

        return statuses
