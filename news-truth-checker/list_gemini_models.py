import requests
from config import Config

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={Config.GEMINI_API_KEY}"
r = requests.get(url, timeout=10)
if r.status_code == 200:
    models = r.json().get("models", [])
    for m in models:
        name = m.get("name", "")
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" in methods:
            print(f"Model: {name}")
else:
    print(f"Error {r.status_code}: {r.text[:300]}")
