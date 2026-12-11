"""
utils/api_tester.py
====================
Standalone script to TEST all API connections without running the full app.

Usage:
    python utils/api_tester.py

This will:
  1. Read .env for API keys
  2. Test GNews, NewsAPI.org, and Google Fact Check APIs
  3. Print a detailed connectivity report
  4. Show a sample query result from each API

Requirements: pip install requests python-dotenv
"""

import os
import sys

# Add parent directory to path so we can import from root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("[WARN] python-dotenv not installed. Reading env vars directly.")

import requests
import json
from datetime import datetime


# ── Color codes for terminal output ───────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"


def header(title: str):
    print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")


def ok(msg: str):
    print(f"  {GREEN}[OK]  {msg}{RESET}")


def fail(msg: str):
    print(f"  {RED}[FAIL] {msg}{RESET}")


def warn(msg: str):
    print(f"  {YELLOW}[WARN] {msg}{RESET}")


def info(msg: str):
    print(f"  {DIM}[INFO] {msg}{RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Environment Check
# ══════════════════════════════════════════════════════════════════════════════

def check_env():
    header("STEP 1 — Environment Variable Check")
    keys = {
        'GNEWS_API_KEY':             os.environ.get('GNEWS_API_KEY', '').strip(),
        'GOOGLE_FACTCHECK_API_KEY':  os.environ.get('GOOGLE_FACTCHECK_API_KEY', '').strip(),
        'NEWS_API_KEY':              os.environ.get('NEWS_API_KEY', '').strip(),
    }

    all_ok = True
    for key, val in keys.items():
        if val and val not in ('YOUR_GNEWS_API_KEY', 'YOUR_GOOGLE_FACTCHECK_API_KEY',
                               'YOUR_NEWSAPI_KEY', ''):
            masked = val[:6] + '***' + val[-3:] if len(val) > 9 else '***'
            ok(f"{key} = {masked}")
        else:
            warn(f"{key} NOT configured (or still placeholder)")
            all_ok = False

    if not all_ok:
        print(f"\n  {YELLOW}To fix: edit .env and add your real API keys.{RESET}")
        print(f"  {YELLOW}Get keys from:{RESET}")
        print(f"  {DIM}  GNews:          https://gnews.io{RESET}")
        print(f"  {DIM}  Google Fact:    https://console.cloud.google.com{RESET}")
        print(f"  {DIM}  NewsAPI.org:    https://newsapi.org{RESET}")

    return keys


# ══════════════════════════════════════════════════════════════════════════════
# 2. GNews API Test
# ══════════════════════════════════════════════════════════════════════════════

def test_gnews(api_key: str):
    header("STEP 2 — GNews API Test")

    if not api_key or api_key in ('YOUR_GNEWS_API_KEY',):
        warn("Skipped — GNEWS_API_KEY not set")
        print_gnews_setup()
        return False

    TEST_QUERY = "India elections 2024"
    URL = "https://gnews.io/api/v4/search"

    print(f"  Query: '{TEST_QUERY}'")
    print(f"  URL: {URL}\n")

    try:
        resp = requests.get(URL, params={
            'q': TEST_QUERY, 'lang': 'en', 'max': 3,
            'sortby': 'relevance', 'apikey': api_key
        }, timeout=8)

        print(f"  HTTP Status: {resp.status_code}")

        if resp.status_code == 200:
            data = resp.json()
            articles = data.get('articles', [])
            ok(f"GNews connected! Found {len(articles)} articles.")
            for i, art in enumerate(articles, 1):
                print(f"\n  [{i}] {art.get('title', 'Untitled')}")
                print(f"      Source: {art.get('source', {}).get('name', 'Unknown')}")
                print(f"      Date:   {art.get('publishedAt', 'Unknown')[:10]}")
                print(f"      URL:    {art.get('url', '')[:70]}...")
            return True

        elif resp.status_code == 401 or resp.status_code == 403:
            fail(f"Authentication failed (HTTP {resp.status_code})")
            fail("Your API key is invalid or expired.")
            print_gnews_setup()

        elif resp.status_code == 429:
            warn("Rate limit reached (HTTP 429)")
            warn("Free plan: 100 requests/day. Try again tomorrow or upgrade.")

        else:
            fail(f"Unexpected HTTP {resp.status_code}")
            try:
                print(f"  Response: {resp.text[:200]}")
            except:
                pass

    except requests.exceptions.Timeout:
        fail("Request timed out (>8s). Check your internet connection.")
    except requests.exceptions.ConnectionError:
        fail("Connection refused. Check your internet or firewall settings.")
    except Exception as e:
        fail(f"Unexpected error: {e}")

    return False


def print_gnews_setup():
    print(f"\n  {CYAN}HOW TO GET A GNEWS API KEY:{RESET}")
    print(f"  {DIM}1. Go to: https://gnews.io{RESET}")
    print(f"  {DIM}2. Click 'Get API Key' (free tier: 100 req/day, 10 articles/req){RESET}")
    print(f"  {DIM}3. Copy your key and add to .env:{RESET}")
    print(f"  {DIM}   GNEWS_API_KEY=your_key_here{RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Google Fact Check API Test
# ══════════════════════════════════════════════════════════════════════════════

def test_google_factcheck(api_key: str):
    header("STEP 3 — Google Fact Check Tools API Test")

    if not api_key or api_key in ('YOUR_GOOGLE_FACTCHECK_API_KEY',):
        warn("Skipped — GOOGLE_FACTCHECK_API_KEY not set")
        print_factcheck_setup()
        return False

    TEST_QUERY = "vaccines cause autism"
    URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    print(f"  Query: '{TEST_QUERY}'")
    print(f"  URL: {URL}\n")

    try:
        resp = requests.get(URL, params={
            'query': TEST_QUERY, 'key': api_key,
            'pageSize': 3, 'languageCode': 'en'
        }, timeout=8)

        print(f"  HTTP Status: {resp.status_code}")

        if resp.status_code == 200:
            data = resp.json()
            claims = data.get('claims', [])
            ok(f"Google Fact Check connected! Found {len(claims)} claim(s).")
            for i, c in enumerate(claims, 1):
                reviews = c.get('claimReview', [])
                rev     = reviews[0] if reviews else {}
                pub     = rev.get('publisher', {})
                print(f"\n  [{i}] Claim:   {c.get('text', '')[:80]}")
                print(f"       Verdict: {rev.get('textualRating', 'Unverified')}")
                print(f"       By:      {pub.get('name', 'Unknown')}")
                print(f"       Date:    {rev.get('reviewDate', 'Unknown')[:10]}")
                print(f"       URL:     {rev.get('url', '')[:70]}...")
            return True

        elif resp.status_code == 400:
            fail("HTTP 400 — Bad Request. Query may be too short.")

        elif resp.status_code == 403:
            fail("HTTP 403 — API key invalid or Fact Check API not enabled.")
            print_factcheck_setup()

        elif resp.status_code == 429:
            warn("HTTP 429 — Quota exceeded. Try again later.")

        else:
            fail(f"HTTP {resp.status_code}")
            try:
                print(f"  Response: {resp.text[:200]}")
            except:
                pass

    except requests.exceptions.Timeout:
        fail("Request timed out.")
    except requests.exceptions.ConnectionError:
        fail("Connection error.")
    except Exception as e:
        fail(f"Error: {e}")

    return False


def print_factcheck_setup():
    print(f"\n  {CYAN}HOW TO GET GOOGLE FACT CHECK API KEY:{RESET}")
    print(f"  {DIM}1. Go to: https://console.cloud.google.com{RESET}")
    print(f"  {DIM}2. Create a project (or select existing){RESET}")
    print(f"  {DIM}3. Navigate to: APIs & Services → Library{RESET}")
    print(f"  {DIM}4. Search: 'Fact Check Tools API' → Enable{RESET}")
    print(f"  {DIM}5. Go to: APIs & Services → Credentials → Create API Key{RESET}")
    print(f"  {DIM}6. Copy the key and add to .env:{RESET}")
    print(f"  {DIM}   GOOGLE_FACTCHECK_API_KEY=your_key_here{RESET}")
    print(f"  {DIM}   NOTE: Fact Check Tools API is FREE (1000 req/day){RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. NewsAPI.org (optional fallback)
# ══════════════════════════════════════════════════════════════════════════════

def test_newsapi(api_key: str):
    header("STEP 4 — NewsAPI.org Test (Optional Fallback)")

    if not api_key or api_key in ('YOUR_NEWSAPI_KEY',):
        warn("Skipped — NEWS_API_KEY not set (optional, GNews is primary)")
        print_newsapi_setup()
        return False

    TEST_QUERY = "climate change"
    URL = "https://newsapi.org/v2/everything"

    print(f"  Query: '{TEST_QUERY}'")
    print(f"  URL: {URL}\n")

    try:
        resp = requests.get(URL, params={
            'q': TEST_QUERY, 'sortBy': 'relevance',
            'pageSize': 3, 'apiKey': api_key
        }, timeout=8)

        print(f"  HTTP Status: {resp.status_code}")

        if resp.status_code == 200:
            data = resp.json()
            articles = data.get('articles', [])
            ok(f"NewsAPI connected! Found {len(articles)} articles.")
            for i, art in enumerate(articles[:3], 1):
                print(f"\n  [{i}] {art.get('title', 'Untitled')[:80]}")
                print(f"       Source: {art.get('source', {}).get('name', 'Unknown')}")
                print(f"       Date:   {(art.get('publishedAt', '') or '')[:10]}")
            return True

        elif resp.status_code == 401:
            fail("HTTP 401 — API key invalid.")
            print_newsapi_setup()
        elif resp.status_code == 426:
            warn("HTTP 426 — Free plan limitation. Developer key cannot query all news.")
            warn("Limitation: Free plan only queries sources published in last 30 days + requires upgrade for full access.")
        elif resp.status_code == 429:
            warn("HTTP 429 — Rate limit exceeded.")
        else:
            fail(f"HTTP {resp.status_code}: {resp.text[:100]}")

    except Exception as e:
        fail(f"Error: {e}")

    return False


def print_newsapi_setup():
    print(f"\n  {CYAN}HOW TO GET NEWSAPI.ORG KEY:{RESET}")
    print(f"  {DIM}1. Go to: https://newsapi.org/register{RESET}")
    print(f"  {DIM}2. Register for a free developer account{RESET}")
    print(f"  {DIM}3. Copy your API key and add to .env:{RESET}")
    print(f"  {DIM}   NEWS_API_KEY=your_key_here{RESET}")
    print(f"  {DIM}   NOTE: Free plan = 100 req/day, 30-day article history{RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Full pipeline test using VerificationEngine
# ══════════════════════════════════════════════════════════════════════════════

def test_verification_pipeline():
    header("STEP 5 — Full Verification Pipeline Test")

    TEST_CLAIM = "Narendra Modi is the Prime Minister of India"
    print(f"  Test claim: '{TEST_CLAIM}'\n")

    try:
        from services.verification_engine import VerificationEngine
        engine = VerificationEngine()
        result = engine.verify(TEST_CLAIM)

        ok(f"Pipeline ran successfully!")
        print(f"\n  Entities extracted:")
        ent = result.get('entities', {})
        print(f"    Persons:       {ent.get('persons', [])}")
        print(f"    Locations:     {ent.get('locations', [])}")
        print(f"    Organizations: {ent.get('organizations', [])}")
        print(f"    Roles:         {ent.get('roles', [])}")
        print(f"    Category:      {ent.get('category', 'unknown')}")
        print(f"\n  Search queries used: {result.get('queries', [])}")
        print(f"\n  Fact-checks found:   {len(result.get('fact_checks', []))}")
        print(f"  News articles found: {len(result.get('news_articles', []))}")
        print(f"\n  Verification status:  {result.get('verification_status', 'UNKNOWN')}")
        print(f"  Evidence strength:    {result.get('evidence_strength', 0)}%")
        print(f"  Explanation:          {result.get('explanation', '')}")

        why = result.get('why_result', [])
        if why:
            print(f"\n  Why this result:")
            for w in why:
                print(f"    • {w}")

    except ImportError as e:
        fail(f"Import error: {e}")
        fail("Make sure you are running from the project root: python utils/api_tester.py")
    except Exception as e:
        fail(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 6. REST API Test (if app is running)
# ══════════════════════════════════════════════════════════════════════════════

def test_rest_api():
    header("STEP 6 — REST API Endpoint Test (POST /api/predict)")

    APP_URL = "http://127.0.0.1:8080/api/predict"
    TEST_TEXT = "NASA scientists have confirmed that drinking orange juice cures all diseases."

    print(f"  Endpoint: POST {APP_URL}")
    print(f"  Payload:  {{\"text\": \"{TEST_TEXT[:60]}...\"}}\n")

    try:
        resp = requests.post(
            APP_URL,
            json={"text": TEST_TEXT},
            timeout=15
        )

        if resp.status_code == 200:
            data = resp.json()
            ok(f"REST API responded OK!")
            print(f"\n  ML Prediction:         {data.get('prediction', 'N/A')}")
            print(f"  Confidence:            {data.get('confidence', 0)}%")
            print(f"  Verification Status:   {data.get('verification_status', 'N/A')}")
            print(f"  Final Result:          {data.get('final_result', 'N/A')}")

            api_v = data.get('api_verification', {})
            print(f"  Fact checks found:     {len(api_v.get('fact_checks', []))}")
            print(f"  News articles found:   {len(api_v.get('news_articles', []))}")
        elif resp.status_code == 503:
            warn("App running but model not loaded (run train_model.py first)")
        else:
            fail(f"HTTP {resp.status_code}: {resp.text[:100]}")

    except requests.exceptions.ConnectionError:
        warn("App not running on port 8080. Start with: python app.py")
        info("This test is optional — app must be running separately.")
    except Exception as e:
        fail(f"Error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print(f"\n{BOLD}{'='*60}")
    print(f"  FAKE NEWS DETECTION - API CONNECTIVITY TESTER")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}{RESET}")

    keys = check_env()

    gnews_ok    = test_gnews(keys['GNEWS_API_KEY'])
    factcheck_ok = test_google_factcheck(keys['GOOGLE_FACTCHECK_API_KEY'])
    newsapi_ok  = test_newsapi(keys['NEWS_API_KEY'])

    test_verification_pipeline()
    test_rest_api()

    # Final summary
    header("SUMMARY")
    print(f"  GNews API:               {('[OK] Connected' if gnews_ok else '[--] Not configured / Error')}")
    print(f"  Google Fact Check API:   {('[OK] Connected' if factcheck_ok else '[--] Not configured / Error')}")
    print(f"  NewsAPI.org (fallback):  {('[OK] Connected' if newsapi_ok else '[--] Not configured / Optional')}")

    if gnews_ok or factcheck_ok:
        print(f"\n  {GREEN}{BOLD}[OK] At least one API is working. The fact-checking pipeline will function.{RESET}")
    else:
        print(f"\n  {YELLOW}{BOLD}[WARN] No APIs connected. The system will still work using ML only.{RESET}")
        print(f"  {YELLOW}  Configure API keys in .env to enable live fact-checking.{RESET}")

    print()
