"""
services/fact_check_api.py
===========================
Google Fact Check Tools API wrapper.
Performs fact-check queries for given search phrases.
Logs search queries and result counts.
"""

import os
import re
import requests

class FactCheckAPI:

    BASE_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    def __init__(self):
        self.api_key = os.environ.get('GOOGLE_FACTCHECK_API_KEY', '').strip()

    def search_claim(self, query: str) -> dict:
        """
        Search Google Fact Check Tools API for claims matching `query`.
        Returns:
            {status: str, count: int, results: list[dict]}
        """
        raw_clean = re.sub(r'[^\w\s]', ' ', query)
        query_clean = re.sub(r'\s+', ' ', raw_clean).strip()
        if not query_clean:
            return {'status': 'Empty Query', 'count': 0, 'results': []}

        if not self.api_key or 'YOUR_' in self.api_key:
            print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> Skipped (No valid GOOGLE_FACTCHECK_API_KEY in .env)")
            return {
                'status': 'No API Key Configured (set GOOGLE_FACTCHECK_API_KEY in .env)',
                'count': 0,
                'results': [],
            }

        try:
            params = {
                'query':        query_clean,
                'key':          self.api_key,
                'pageSize':     5,
                'languageCode': 'en',
            }
            resp = requests.get(self.BASE_URL, params=params, timeout=5)

            if resp.status_code == 200:
                data    = resp.json()
                claims  = data.get('claims', [])
                results = []
                for c in claims[:5]:
                    reviews = c.get('claimReview', [])
                    rev     = reviews[0] if reviews else {}
                    pub     = rev.get('publisher', {})
                    results.append({
                        'claim':       c.get('text', 'Claim'),
                        'claimant':    c.get('claimant', 'Unknown'),
                        'publisher':   pub.get('name', 'Fact Checker'),
                        'verdict':     rev.get('textualRating', 'Unverified'),
                        'url':         rev.get('url', '#'),
                        'review_date': (rev.get('reviewDate', '') or '')[:10],
                        'source_type': 'Google Fact Check'
                    })
                print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> Found {len(results)} fact-checks")
                return {'status': 'OK', 'count': len(results), 'results': results}

            elif resp.status_code == 400:
                print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> HTTP 400 (Query too short/invalid)")
                return {'status': 'Query too short or invalid', 'count': 0, 'results': []}
            elif resp.status_code == 403:
                print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> HTTP 403 (Invalid/expired API key)")
                return {'status': 'Invalid or expired API key', 'count': 0, 'results': []}
            elif resp.status_code == 429:
                print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> HTTP 429 (Quota exceeded)")
                return {'status': 'Quota exceeded', 'count': 0, 'results': []}
            else:
                print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> HTTP {resp.status_code}")
                return {'status': f'HTTP {resp.status_code}', 'count': 0, 'results': []}

        except Exception as exc:
            print(f"[VERIFICATION LOG] FACT CHECK QUERY: '{query_clean}' -> Error: {exc}")
            return {'status': f'Error: {exc}', 'count': 0, 'results': []}

