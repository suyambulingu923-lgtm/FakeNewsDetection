"""Final diagnostic: test gemini-3.8-flash and gemini-3.5-flash-lite with search grounding"""
import json, requests, time
from config import Config

models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

for model in models:
    print(f"\n{'='*60}")
    print(f"Model: {model}")
    url = f"{Config.GEMINI_API_URL}/{model}:generateContent?key={Config.GEMINI_API_KEY}"
    
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "What are today's major news headlines in India? October 4, 2026."}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1000}
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=45)
        print(f"Status: {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            cand = data["candidates"][0]
            grounding = cand.get("groundingMetadata", {})
            chunks = grounding.get("groundingChunks", [])
            queries = grounding.get("webSearchQueries", [])
            supports = grounding.get("groundingSupports", [])
            print(f"GROUNDING: {bool(grounding)}")
            print(f"  webSearchQueries: {queries}")
            print(f"  groundingChunks: {len(chunks)}")
            print(f"  groundingSupports: {len(supports)}")
            for c in chunks[:5]:
                w = c.get("web", {})
                print(f"  CHUNK: {w.get('title','')[:50]}")
                print(f"         {w.get('uri','')[:80]}")
            # Text
            for p in cand.get("content", {}).get("parts", []):
                if "text" in p:
                    print(f"\nRESPONSE: {p['text'][:300]}")
                    break
            print("STATUS: SUCCESS")
        else:
            print(f"ERROR: {resp.text[:300]}")
    except Exception as e:
        print(f"EXCEPTION: {e}")
    time.sleep(2)

# Also try: Google Programmable Search Engine (free tier)
print(f"\n{'='*60}")
print("Testing Google Custom Search alternative...")
# Try using requests to get Google search results via scraping
try:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    g = requests.get("https://www.google.com/search?q=NASA+Artemis+2026&num=5", headers=headers, timeout=10)
    print(f"Google direct: {g.status_code}, len={len(g.text)}")
    if g.status_code == 200 and "captcha" not in g.text.lower():
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(g.text, "lxml")
        # Google search results are in div.g or div[data-hveid]
        divs = soup.select("div.g, div.tF2Cxc")
        print(f"Result divs: {len(divs)}")
except Exception as e:
    print(f"Google error: {e}")
