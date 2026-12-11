"""
Test full end-to-end verification pipeline
"""
import json
from services.internet_search import search_claim
from services.verdict_engine import analyze_evidence

claim = "India won T20 World Cup 2024"
print(f"=== Testing Claim: '{claim}' ===")

print("\n1. Running Internet Search...")
search_res = search_claim(claim, fetch_content=True)
print(f"Search executed: {search_res['search_executed']}")
print(f"Total results: {search_res['total_results']}")
print(f"High trust count: {search_res['high_trust_count']}")
for r in search_res['results'][:3]:
    print(f" - [{r['trust_level']}] {r['title']} ({r['domain']})")

print("\n2. Analyzing Evidence with AI (Gemini primary -> Groq fallback)...")
try:
    verdict = analyze_evidence(claim, search_res)
    print("\nVERDICT RECEIVED:")
    print(json.dumps(verdict, indent=2))
except Exception as e:
    print(f"ERROR: {e}")
