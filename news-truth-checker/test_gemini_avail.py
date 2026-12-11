import requests
from config import Config

models = ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-2.5-flash", "gemini-3.8-flash"]

for m in models:
    url = f"{Config.GEMINI_API_URL}/{m}:generateContent?key={Config.GEMINI_API_KEY}"
    payload = {"contents": [{"role": "user", "parts": [{"text": "Hello, respond with OK"}]}]}
    try:
        r = requests.post(url, json=payload, timeout=5)
        print(f"{m}: HTTP {r.status_code}")
        if r.status_code == 200:
            print(f"  Response: {r.json()['candidates'][0]['content']['parts'][0]['text'].strip()}")
    except Exception as e:
        print(f"{m}: Error {e}")
