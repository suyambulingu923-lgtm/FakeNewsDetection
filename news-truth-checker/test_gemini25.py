import requests
from config import Config

model = "gemini-2.5-flash"
url = f"{Config.GEMINI_API_URL}/{model}:generateContent?key={Config.GEMINI_API_KEY}"
payload = {"contents": [{"role": "user", "parts": [{"text": "Say Gemini 2.5 Flash works!"}]}]}
r = requests.post(url, json=payload, timeout=10)
print(f"Status: {r.status_code}")
if r.status_code == 200:
    print(f"Output: {r.json()['candidates'][0]['content']['parts'][0]['text']}")
else:
    print(f"Error: {r.text}")
