"""Test: Does duckduckgo-search library bypass the captcha?"""
from duckduckgo_search import DDGS

print("Testing duckduckgo-search library...")
ddgs = DDGS()

print("\n--- NEWS search ---")
try:
    news = list(ddgs.news("India news today", max_results=5))
    print(f"News results: {len(news)}")
    for r in news:
        print(f"  Title: {r.get('title','')[:60]}")
        print(f"  URL:   {r.get('url','')[:70]}")
        print(f"  Date:  {r.get('date','')}")
        print(f"  Source: {r.get('source','')}")
        print()
except Exception as e:
    print(f"News search error: {e}")

print("\n--- TEXT search ---")
try:
    text = list(ddgs.text("NASA Artemis mission 2024", max_results=5))
    print(f"Text results: {len(text)}")
    for r in text:
        print(f"  Title: {r.get('title','')[:60]}")
        print(f"  URL:   {r.get('href','')[:70]}")
        print(f"  Body:  {r.get('body','')[:80]}")
        print()
except Exception as e:
    print(f"Text search error: {e}")
