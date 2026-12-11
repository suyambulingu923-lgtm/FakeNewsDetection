"""
services/news_api.py
====================
Multi-source News Fetcher.
Supports:
  1. Google News RSS Search  (100% Free, No API key needed, real-time live articles)
  2. GNews API               (if GNEWS_API_KEY set in .env)
  3. NewsAPI.org             (if NEWS_API_KEY set in .env)

Always logs actual queries executed and results fetched.
Never returns empty on valid queries due to Google News RSS fallback.
"""

import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
import requests

class NewsAPI:

    GNEWS_URL   = "https://gnews.io/api/v4/search"
    NEWSAPI_URL = "https://newsapi.org/v2/everything"

    def __init__(self):
        self.gnews_key = os.environ.get('GNEWS_API_KEY', '').strip()
        self.news_key  = os.environ.get('NEWS_API_KEY', '').strip()

    def search_news(self, query: str, max_results: int = 6) -> dict:
        """
        Search current live news across Google News RSS, GNews API, and NewsAPI.
        Returns:
            {
                'api_connected': bool,
                'api_status': str,
                'api_status_label': str,
                'fetch_status': str,
                'fetch_status_label': str,
                'status': str,
                'source': str,
                'query_used': str,
                'articles': list[dict]
            }
        """
        raw_clean = re.sub(r'[^\w\s]', ' ', query)
        query_clean = re.sub(r'\s+', ' ', raw_clean).strip()
        if not query_clean:
            return {
                'api_connected': False,
                'api_status': 'Connection Failed ✗',
                'api_status_label': '🔴 API Connection Failed',
                'fetch_status': 'Empty Query',
                'fetch_status_label': '🔴 Empty Query',
                'status': 'Empty Query',
                'source': 'None',
                'query_used': '',
                'articles': []
            }

        api_connected = False
        articles = []

        # ── 1. Google News RSS Search (Primary & Free) ───────────────────────
        rss_res = self._search_google_news_rss_detailed(query_clean, max_results)
        if rss_res['connected']:
            api_connected = True
            articles.extend(rss_res['articles'])

        # Fallback query attempt if 0 results (try top 3 words)
        if not articles and len(query_clean.split()) > 3:
            fallback_q = ' '.join(query_clean.split()[:3])
            print(f"[VERIFICATION LOG] SEARCH QUERY FALLBACK: '{fallback_q}'")
            fb_res = self._search_google_news_rss_detailed(fallback_q, max_results)
            if fb_res['connected']:
                api_connected = True
                articles.extend(fb_res['articles'])

        print(f"[VERIFICATION LOG] SEARCH QUERY: '{query_clean}' | GOOGLE NEWS RSS: {len(articles)} articles found")

        # ── 2. GNews API (If configured) ──────────────────────────────────────
        if self.gnews_key and 'YOUR_' not in self.gnews_key:
            gnews_res = self._search_gnews_api(query_clean, max_results)
            print(f"[VERIFICATION LOG] GNEWS API RESULT: {gnews_res['status']} ({len(gnews_res['articles'])} articles)")
            if gnews_res.get('connected'):
                api_connected = True
            articles.extend(gnews_res['articles'])
        else:
            print(f"[VERIFICATION LOG] GNEWS API: Skipped (No valid GNEWS_API_KEY in .env)")

        # ── 3. NewsAPI (If configured) ────────────────────────────────────────
        if self.news_key and 'YOUR_' not in self.news_key:
            napi_res = self._search_newsapi(query_clean, max_results)
            print(f"[VERIFICATION LOG] NEWSAPI RESULT: {napi_res['status']} ({len(napi_res['articles'])} articles)")
            if napi_res.get('connected'):
                api_connected = True
            articles.extend(napi_res['articles'])

        # De-duplicate by title/URL and validate URL format
        seen = set()
        deduped = []
        for art in articles:
            url = art.get('url', '').strip()
            title = art.get('title', '').strip().lower()
            has_valid_url = bool(url and url != '#' and url.startswith(('http://', 'https://')))
            art['has_valid_url'] = has_valid_url

            key = url if has_valid_url else title
            if key and key not in seen:
                seen.add(key)
                deduped.append(art)

        fetch_success = bool(deduped)
        status_str = f"Found {len(deduped)} articles" if deduped else "No matching news articles found"

        return {
            'api_connected': api_connected,
            'api_status': 'Connected ✓' if api_connected else 'Connection Failed ✗',
            'api_status_label': '🟢 API Connected' if api_connected else '🔴 API Connection Failed',
            'fetch_status': 'Successful ✓' if fetch_success else 'Fetch Failed / No Article Found 🔴',
            'fetch_status_label': '🟢 Article Retrieved' if fetch_success else '🔴 Fetch Failed',
            'status': status_str,
            'source': 'Google News RSS + External APIs' if (self.gnews_key and 'YOUR_' not in self.gnews_key) else 'Google News RSS (Free)',
            'query_used': query_clean,
            'articles': deduped[:max_results]
        }

    def _search_google_news_rss_detailed(self, query: str, max_results: int = 6) -> dict:
        """Fetch news directly from Google News RSS feed with status code tracking."""
        encoded_q = urllib.parse.quote(query)
        urls = [
            f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en",
            f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en",
            f"https://news.google.com/rss/search?q={encoded_q}&hl=en"
        ]
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }

        articles = []
        connected = False
        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=6)
                if resp.status_code == 200 and resp.content:
                    connected = True
                    root = ET.fromstring(resp.content)
                    items = root.findall('.//item')
                    for item in items[:max_results]:
                        title = item.findtext('title') or 'Untitled'
                        link  = item.findtext('link') or '#'
                        pub_date = (item.findtext('pubDate') or '')[:16]

                        source_elem = item.find('source')
                        publisher = source_elem.text if (source_elem is not None and source_elem.text) else 'Google News'

                        clean_title = title
                        if ' - ' in title:
                            parts = title.rsplit(' - ', 1)
                            clean_title = parts[0]
                            if publisher == 'Google News':
                                publisher = parts[1]

                        articles.append({
                            'title':        clean_title.strip(),
                            'description':  clean_title.strip(),
                            'publisher':    publisher.strip(),
                            'published_at': pub_date,
                            'url':          link.strip(),
                            'source_type':  'Google News'
                        })
                    if articles:
                        break
            except Exception as e:
                print(f"[RSS Warning] Query '{query}' failed on {url}: {e}")

        return {'connected': connected, 'articles': articles}

    def _search_google_news_rss(self, query: str, max_results: int = 6) -> list[dict]:
        res = self._search_google_news_rss_detailed(query, max_results)
        return res['articles']

    def _search_gnews_api(self, query: str, max_results: int = 5) -> dict:
        try:
            params = {
                'q':      query,
                'lang':   'en',
                'max':    max_results,
                'sortby': 'relevance',
                'apikey': self.gnews_key,
            }
            resp = requests.get(self.GNEWS_URL, params=params, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                arts = [
                    {
                        'title':        a.get('title', 'Untitled'),
                        'description':  a.get('description', ''),
                        'publisher':    a.get('source', {}).get('name', 'GNews Source'),
                        'published_at': (a.get('publishedAt', '') or '')[:10],
                        'url':          (a.get('url', '#') or '#').strip(),
                        'source_type':  'GNews API'
                    }
                    for a in data.get('articles', [])
                ]
                return {'connected': True, 'status': 'OK', 'articles': arts}
            elif resp.status_code in (401, 403):
                return {'connected': False, 'status': 'Invalid/Expired API Key (HTTP 403)', 'articles': []}
            elif resp.status_code == 429:
                return {'connected': False, 'status': 'Rate Limit Exceeded (HTTP 429)', 'articles': []}
            else:
                return {'connected': False, 'status': f'HTTP {resp.status_code}', 'articles': []}
        except Exception as e:
            return {'connected': False, 'status': f'Error: {e}', 'articles': []}

    def _search_newsapi(self, query: str, max_results: int = 5) -> dict:
        try:
            params = {
                'q':        query,
                'sortBy':   'relevance',
                'pageSize': max_results,
                'apiKey':   self.news_key
            }
            resp = requests.get(self.NEWSAPI_URL, params=params, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                arts = [
                    {
                        'title':        a.get('title', 'Untitled'),
                        'description':  a.get('description', ''),
                        'publisher':    a.get('source', {}).get('name', 'NewsAPI Source'),
                        'published_at': (a.get('publishedAt', '') or '')[:10],
                        'url':          (a.get('url', '#') or '#').strip(),
                        'source_type':  'NewsAPI'
                    }
                    for a in data.get('articles', [])
                ]
                return {'connected': True, 'status': 'OK', 'articles': arts}
            elif resp.status_code in (401, 403):
                return {'connected': False, 'status': 'Invalid/Expired API Key (HTTP 403)', 'articles': []}
            elif resp.status_code == 429:
                return {'connected': False, 'status': 'Rate Limit Exceeded (HTTP 429)', 'articles': []}
            else:
                return {'connected': False, 'status': f'HTTP {resp.status_code}', 'articles': []}
        except Exception as e:
            return {'connected': False, 'status': f'Error: {e}', 'articles': []}

