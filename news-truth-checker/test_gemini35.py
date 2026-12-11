import requests
from config import Config

for model in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"]:
    url = f"{Config.GEMINI_API_URL}/{model}:generateContent?key={Config.GEMINI_API_KEY}"
    payload = {"contents": [{"role": "user", "parts": [{"text": "Hello! Reply with 'OK'"}]}]}
    r = requests.post(url, json=payload, timeout=10)
    print(f"{model}: Status {r.status_code}")
    if r.status_code == 200:
        print(f"  Result: {r.json()['candidates'][0]['content']['parts'][0]['text'].strip()}")
    else:
        print(f"  Error: {r.text[:200]}")
