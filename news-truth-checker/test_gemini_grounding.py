"""Test: Does Gemini Search Grounding work?"""
import json
import requests
from config import Config

print("Testing Gemini with Google Search grounding...")
print(f"Model: {Config.GEMINI_MODEL}")
print(f"API Key set: {'Yes' if Config.GEMINI_API_KEY else 'No'}")

url = (
    f"{Config.GEMINI_API_URL}/{Config.GEMINI_MODEL}"
    f":generateContent?key={Config.GEMINI_API_KEY}"
)

payload = {
    "contents": [
        {
            "role": "user",
            "parts": [{"text": "Search online: What are the latest news headlines today, October 4 2026? Return the headlines and source URLs you find."}]
        }
    ],
    "tools": [{"google_search": {}}],
    "generationConfig": {
        "temperature": 0.1,
        "maxOutputTokens": 1500,
    }
}

try:
    resp = requests.post(url, json=payload, timeout=45)
    print(f"HTTP Status: {resp.status_code}")
    
    if resp.status_code != 200:
        print(f"Error: {resp.text[:500]}")
    else:
        data = resp.json()
        candidate = data.get("candidates", [{}])[0]
        
        # Check for grounding metadata
        grounding = candidate.get("groundingMetadata", {})
        print(f"\nGrounding metadata present: {bool(grounding)}")
        
        if grounding:
            queries = grounding.get("webSearchQueries", [])
            chunks = grounding.get("groundingChunks", [])
            supports = grounding.get("groundingSupports", [])
            
            print(f"Search queries used: {queries}")
            print(f"Grounding chunks (sources): {len(chunks)}")
            print(f"Grounding supports: {len(supports)}")
            
            for i, chunk in enumerate(chunks[:5]):
                web = chunk.get("web", {})
                print(f"  Source [{i}]: {web.get('title', '')[:60]}")
                print(f"             {web.get('uri', '')[:80]}")
        
        # Check text response
        parts = candidate.get("content", {}).get("parts", [])
        for part in parts:
            if "text" in part:
                print(f"\nAI Response (first 500 chars):")
                print(part["text"][:500])
                break
            
except Exception as e:
    print(f"Error: {e}")
