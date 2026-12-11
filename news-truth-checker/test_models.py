"""Test: Gemini grounding with different model + test Groq fallback"""
import json, requests, time
from config import Config

# Try models that support search grounding
models_to_try = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite", 
    "gemini-1.5-flash",
]

for model in models_to_try:
    print(f"\nTrying model: {model}")
    url = f"{Config.GEMINI_API_URL}/{model}:generateContent?key={Config.GEMINI_API_KEY}"
    
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "What are today's top news headlines?"}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 800}
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=30)
        print(f"  Status: {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            cand = data.get("candidates", [{}])[0]
            grounding = cand.get("groundingMetadata", {})
            chunks = grounding.get("groundingChunks", [])
            queries = grounding.get("webSearchQueries", [])
            print(f"  Grounding: {bool(grounding)}, Chunks: {len(chunks)}, Queries: {queries[:2]}")
            for c in chunks[:3]:
                w = c.get("web", {})
                print(f"    -> {w.get('title','')[:50]} | {w.get('uri','')[:60]}")
            # Get text
            for p in cand.get("content", {}).get("parts", []):
                if "text" in p:
                    print(f"  Response: {p['text'][:200]}")
                    break
            print("  SUCCESS!")
            break
        else:
            err = resp.text[:200]
            print(f"  Error: {err}")
    except Exception as e:
        print(f"  Exception: {e}")
    
    time.sleep(1)

# Also test: can we use Google Custom Search JSON API or SerpAPI?
# Test if lite.duckduckgo.com works differently
print("\n" + "=" * 60)
print("Testing DuckDuckGo Lite...")
lite_url = "https://lite.duckduckgo.com/lite/?q=NASA+Artemis+mission"
resp2 = requests.get(lite_url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=10)
print(f"Lite Status: {resp2.status_code}, Length: {len(resp2.text)}")
if "captcha" in resp2.text.lower() or "bot" in resp2.text.lower():
    print("  BLOCKED by captcha!")
else:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(resp2.text, "lxml")
    links = soup.select("a.result-link, td a[href]")
    print(f"  Links found: {len(links)}")
    for a in links[:5]:
        print(f"    {a.get('href','')[:70]}")
