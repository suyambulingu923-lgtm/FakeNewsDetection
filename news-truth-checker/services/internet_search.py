"""
services/internet_search.py
============================
Real internet search using duckduckgo-search library + page content extraction.

PREVIOUS BUG: Used raw HTML scraping of html.duckduckgo.com which was
              CAPTCHA-blocked, silently returning 0 results.

FIX: Uses the duckduckgo-search library (pip install duckduckgo-search)
     which properly bypasses CAPTCHA and returns real results.

Search strategy:
  1. Generate multiple targeted queries from the claim
  2. Run each query through DDG news search (real-time results)
  3. Run main query through DDG text search (broader web)
  4. Deduplicate by URL
  5. Fetch full page content from top results
  6. Return structured evidence with search verification metadata

Security:
  - All fetched content treated as UNTRUSTED
  - Prompt injection patterns stripped
  - URLs validated before display
  - Timeouts enforced
"""

import re
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Optional

import requests
from bs4 import BeautifulSoup

# Import the actual working DDG library
try:
    from duckduckgo_search import DDGS
    _DDGS_AVAILABLE = True
except ImportError:
    _DDGS_AVAILABLE = False
    print("[CRITICAL] duckduckgo-search not installed. Run: pip install duckduckgo-search")


# ── Constants ─────────────────────────────────────────────────────
_MAX_BODY_CHARS   = 2500   # Max text per page
_FETCH_TIMEOUT    = 8      # Seconds per page fetch
_SEARCH_DELAY     = 0.5    # Delay between DDG queries
_MAX_FETCH_PAGES  = 6      # Max pages to fetch full content from

# Trust tiers
_HIGH_TRUST_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "theguardian.com", "nytimes.com", "washingtonpost.com",
    "bloomberg.com", "wsj.com", "ft.com", "economist.com",
    "npr.org", "cnn.com", "nbcnews.com", "cbsnews.com",
    "abcnews.go.com", "politico.com", "axios.com",
    "aljazeera.com", "dw.com", "france24.com", "afp.com",
    "time.com", "thehill.com", "wired.com", "arstechnica.com",
    "techcrunch.com", "theverge.com",
    "hindustantimes.com", "ndtv.com", "thehindu.com",
    "timesofindia.indiatimes.com", "indianexpress.com",
    "tribuneindia.com", "deccanherald.com", "livemint.com",
    "gov.in", "gov.uk", "europa.eu", "un.org",
    "who.int", "worldbank.org", "imf.org",
    "nasa.gov", "nih.gov", "cdc.gov", "fbi.gov",
    "espn.com", "sportingnews.com", "cricbuzz.com",
}

_LOW_TRUST_DOMAINS = {
    "reddit.com", "twitter.com", "x.com", "facebook.com",
    "instagram.com", "tiktok.com", "youtube.com", "quora.com",
    "pinterest.com", "tumblr.com", "medium.com",
    "blogspot.com", "wordpress.com",
}

# HTTP session for page fetching
_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
})


# ── Helpers ───────────────────────────────────────────────────────

def _is_valid_url(url: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return False
    try:
        p = urllib.parse.urlparse(url)
        return bool(p.scheme and p.netloc and "." in p.netloc)
    except Exception:
        return False


def _domain_from_url(url: str) -> str:
    try:
        netloc = urllib.parse.urlparse(url).netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def _trust_level(text: str) -> str:
    if not text:
        return "MEDIUM"
    t = text.lower().strip()
    high_keywords = [
        "reuters", "ap news", "apnews", "bbc", "guardian", "nytimes", "washington post",
        "bloomberg", "wsj", "ft.com", "financial times", "economist", "npr", "cnn",
        "nbc", "cbs", "abc news", "politico", "axios", "al jazeera", "aljazeera",
        "dw", "france24", "afp", "time", "hill", "wired", "arstechnica", "techcrunch",
        "hindustan times", "ndtv", "the hindu", "times of india", "indian express",
        "gov", "europa", "un.org", "who", "espn", "cricinfo", "cricbuzz"
    ]
    if any(kw in t for kw in high_keywords):
        return "HIGH"
    if any(d in t for d in _LOW_TRUST_DOMAINS):
        return "LOW"
    return "MEDIUM"


def _sanitize_text(text: str) -> str:
    """Strip prompt-injection patterns from fetched content."""
    if not text:
        return ""
    text = re.sub(r"(?i)(ignore\s+(previous|above|all).{0,60}instruction)", "[REMOVED]", text)
    text = re.sub(r"(?i)(system\s*prompt|you are now|act as|jailbreak)", "[REMOVED]", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_pub_date(soup) -> str:
    """Extract publication date from HTML meta tags."""
    for meta in soup.find_all("meta"):
        prop = (meta.get("property") or meta.get("name") or "").lower()
        if any(kw in prop for kw in ["publishe", "date", "time", "created"]):
            val = meta.get("content", "").strip()
            if val and len(val) >= 8:
                return val
    # Try <time> tags
    time_tag = soup.find("time")
    if time_tag:
        return time_tag.get("datetime", "") or time_tag.get_text(strip=True)
    return ""


def _extract_body(html: str, max_chars: int = _MAX_BODY_CHARS) -> str:
    """Extract readable article text from HTML."""
    try:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header",
                         "aside", "form", "noscript", "iframe", "svg"]):
            tag.decompose()

        for selector in ["article", "main", "[role='main']",
                         ".article-body", ".post-content", ".entry-content",
                         "#article-body", ".story-body", ".article-content"]:
            node = soup.select_one(selector)
            if node:
                text = node.get_text(separator="\n", strip=True)
                if len(text) > 150:
                    return _sanitize_text(text[:max_chars])

        body = soup.find("body")
        if body:
            return _sanitize_text(body.get_text(separator="\n", strip=True)[:max_chars])
    except Exception:
        pass
    return ""


def fetch_page(url: str) -> dict:
    """
    Fetch a URL and extract article content + metadata.
    Returns dict with url, title, body_text, publish_date, fetch_success.
    """
    result = {
        "url": url,
        "title": "",
        "body_text": "",
        "publish_date": "",
        "fetch_success": False,
    }
    if not _is_valid_url(url):
        return result

    try:
        resp = _SESSION.get(url, timeout=_FETCH_TIMEOUT, allow_redirects=True)
        ct = resp.headers.get("content-type", "")
        if resp.status_code == 200 and "text/html" in ct:
            soup = BeautifulSoup(resp.text, "lxml")
            title_tag = soup.find("title")
            result["title"] = title_tag.get_text(strip=True) if title_tag else ""
            result["body_text"] = _extract_body(resp.text)
            result["publish_date"] = _extract_pub_date(soup)
            result["fetch_success"] = bool(result["body_text"])
    except Exception as exc:
        print(f"[FETCH] Failed {url[:60]}: {exc}")

    return result


import xml.etree.ElementTree as ET
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="bs4")


def _google_news_rss_search(query: str, max_results: int = 8) -> list[dict]:
    """Fetch fresh news articles from Google News RSS feed."""
    results = []
    try:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        resp = _SESSION.get(url, timeout=_FETCH_TIMEOUT)
        if resp.status_code == 200:
            root = ET.fromstring(resp.text)
            items = root.findall(".//item")
            for item in items[:max_results]:
                title = item.findtext("title", "")
                link = item.findtext("link", "")
                pub_date = item.findtext("pubDate", "")
                source_elem = item.find("source")
                source_name = source_elem.text if source_elem is not None else ""

                clean_title = title
                if " - " in title and not source_name:
                    parts = title.rsplit(" - ", 1)
                    clean_title = parts[0]
                    source_name = parts[1]

                domain = _domain_from_url(link) or _domain_from_url(source_name)
                results.append({
                    "title":       _sanitize_text(clean_title),
                    "url":         link,
                    "snippet":     _sanitize_text(f"{clean_title} ({source_name}, {pub_date})"),
                    "date":        pub_date,
                    "source_name": source_name or domain,
                    "domain":      domain,
                    "trust_level": _trust_level(domain or source_name.lower()),
                    "search_type": "news_rss",
                })
    except Exception as exc:
        print(f"[SEARCH] Google News RSS failed for '{query[:50]}': {exc}")
    return results


# ── Core Search ───────────────────────────────────────────────────

def _ddgs_news_search(query: str, max_results: int = 5) -> list[dict]:
    """Search DuckDuckGo News via the library. Returns list of result dicts."""
    if not _DDGS_AVAILABLE:
        return []
    try:
        ddgs = DDGS()
        raw = list(ddgs.news(query, max_results=max_results))
        results = []
        for r in raw:
            url = r.get("url", "")
            if not _is_valid_url(url):
                continue
            domain = _domain_from_url(url)
            results.append({
                "title":       _sanitize_text(r.get("title", "")),
                "url":         url,
                "snippet":     _sanitize_text(r.get("body", "")),
                "date":        r.get("date", ""),
                "source_name": r.get("source", domain),
                "domain":      domain,
                "trust_level": _trust_level(domain),
                "search_type": "news",
            })
        return results
    except Exception as exc:
        print(f"[SEARCH] DDG news failed for '{query[:50]}': {exc}")
        return []


def _ddgs_text_search(query: str, max_results: int = 5) -> list[dict]:
    """Search DuckDuckGo Text via the library. Returns list of result dicts."""
    if not _DDGS_AVAILABLE:
        return []
    try:
        ddgs = DDGS()
        raw = list(ddgs.text(query, max_results=max_results))
        results = []
        for r in raw:
            url = r.get("href", "")
            if not _is_valid_url(url):
                continue
            domain = _domain_from_url(url)
            results.append({
                "title":       _sanitize_text(r.get("title", "")),
                "url":         url,
                "snippet":     _sanitize_text(r.get("body", "")),
                "date":        "",
                "source_name": domain,
                "domain":      domain,
                "trust_level": _trust_level(domain),
                "search_type": "web",
            })
        return results
    except Exception as exc:
        print(f"[SEARCH] DDG text failed for '{query[:50]}': {exc}")
        return []


def _generate_search_queries(claim_text: str) -> list[str]:
    """Generate multiple targeted search queries from the claim."""
    short = claim_text.strip()[:500]
    queries = []

    # 1. Exact claim (first sentence or first ~150 chars)
    sentences = re.split(r'[.!?\n]', short)
    first = sentences[0].strip() if sentences else short[:150]
    if len(first) > 15:
        queries.append(first[:200])

    # 2. Extract names/entities and create targeted query
    names = re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+', short)
    if names:
        queries.append(f"{names[0]} news")

    # 3. Add news-qualified query
    queries.append(f"{short[:120]} news")

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for q in queries:
        q_lower = q.strip().lower()
        if q_lower and q_lower not in seen:
            seen.add(q_lower)
            unique.append(q.strip())

    return unique[:3]


# ── Main Entry Point ──────────────────────────────────────────────

def search_claim(claim_text: str, fetch_content: bool = True) -> dict:
    """
    Main search function. Performs multi-query internet search for a claim.

    Returns dict with MANDATORY verification fields:
    {
        "search_executed":   bool   — True only if at least one query succeeded
        "search_provider":   str    — "Google News RSS + DuckDuckGo"
        "search_timestamp":  str    — ISO timestamp
        "queries_used":      [str]  — Actual queries run
        "total_results":     int    — Total unique results found
        "sources_retrieved": int    — URLs where content was fetched
        "sources_opened":    int    — URLs where content was successfully extracted
        "high_trust_count":  int    — High-trust source count
        "results":           [dict] — Search results with optional body_text
    }
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    queries = _generate_search_queries(claim_text)

    print(f"[SEARCH] Timestamp: {timestamp}")
    print(f"[SEARCH] Provider: Google News RSS + DuckDuckGo")
    print(f"[SEARCH] Queries: {queries}")

    all_results = []
    seen_urls = set()

    for i, query in enumerate(queries):
        if i > 0:
            time.sleep(_SEARCH_DELAY)

        print(f"[SEARCH] Query {i+1}/{len(queries)}: {query[:60]}...")

        # 1. Google News RSS search (100% reliable, zero rate limits)
        rss_hits = _google_news_rss_search(query, max_results=8)
        for hit in rss_hits:
            if hit["url"] not in seen_urls:
                seen_urls.add(hit["url"])
                hit["query_source"] = query
                all_results.append(hit)

        # 2. DDG News search
        news_hits = _ddgs_news_search(query, max_results=5)
        for hit in news_hits:
            if hit["url"] not in seen_urls:
                seen_urls.add(hit["url"])
                hit["query_source"] = query
                all_results.append(hit)

        # 3. DDG Text search
        text_hits = _ddgs_text_search(query, max_results=3)
        for hit in text_hits:
            if hit["url"] not in seen_urls:
                seen_urls.add(hit["url"])
                hit["query_source"] = query
                all_results.append(hit)

    print(f"[RESULTS] Total unique results: {len(all_results)}")

    # Fetch full page content from top results (HIGH trust first)
    sources_retrieved = 0
    sources_opened = 0

    if fetch_content and all_results:
        # Sort: HIGH trust first, then news results before web
        sorted_for_fetch = sorted(
            all_results,
            key=lambda r: (
                0 if r["trust_level"] == "HIGH" else 1 if r["trust_level"] == "MEDIUM" else 2,
                0 if r["search_type"] == "news" else 1,
            )
        )

        for result in sorted_for_fetch[:_MAX_FETCH_PAGES]:
            sources_retrieved += 1
            page = fetch_page(result["url"])
            result["body_text"]    = page["body_text"]
            result["page_title"]   = page["title"]
            result["publish_date"] = page["publish_date"] or result.get("date", "")
            result["fetch_success"] = page["fetch_success"]

            if page["fetch_success"]:
                sources_opened += 1
                print(f"[OPEN] OK: {result['url'][:60]}")
            else:
                print(f"[OPEN] FAIL: {result['url'][:60]}")

            time.sleep(0.3)

        # Ensure remaining results have empty body_text
        for r in all_results:
            if "body_text" not in r:
                r["body_text"] = ""
                r["fetch_success"] = False

    high_trust = sum(1 for r in all_results if r["trust_level"] == "HIGH")
    search_executed = len(all_results) > 0

    print(f"[SEARCH] search_executed: {search_executed}")
    print(f"[SEARCH] high_trust_count: {high_trust}")
    print(f"[SEARCH] sources_retrieved: {sources_retrieved}")
    print(f"[SEARCH] sources_opened: {sources_opened}")

    return {
        "search_executed":   search_executed,
        "search_provider":   "DuckDuckGo",
        "search_timestamp":  timestamp,
        "queries_used":      queries,
        "total_results":     len(all_results),
        "sources_retrieved": sources_retrieved,
        "sources_opened":    sources_opened,
        "high_trust_count":  high_trust,
        "results":           all_results,
    }
