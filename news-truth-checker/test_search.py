"""Test: Does the DuckDuckGo search actually return results?"""
from services.internet_search import search_claim, _search_duckduckgo

print("=" * 60)
print("TEST 1: Raw DuckDuckGo search")
print("=" * 60)
raw = _search_duckduckgo("NASA Artemis mission 2024")
print(f"Raw results: {len(raw)}")
for i, r in enumerate(raw):
    print(f"  [{i}] {r.get('title','')[:70]}")
    print(f"       URL: {r.get('url','')[:80]}")
    print(f"       Snippet: {r.get('snippet','')[:80]}")
    print()

print("=" * 60)
print("TEST 2: Full search_claim()")
print("=" * 60)
r = search_claim("India wins cricket world cup", fetch_content=False)
print(f"search_succeeded: {r['search_succeeded']}")
print(f"result count: {len(r['results'])}")
print(f"queries_run: {r['queries_run']}")
for i, res in enumerate(r['results'][:5]):
    print(f"  [{i}] title: {res.get('title','')[:60]}")
    print(f"       url:   {res.get('url','')[:80]}")
    print(f"       trust: {res.get('trust_score','?')}")
    print()
