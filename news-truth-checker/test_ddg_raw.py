"""Diagnose: What does DuckDuckGo HTML actually look like?"""
import requests
import urllib.parse

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
})

query = "NASA Artemis mission"
encoded = urllib.parse.quote_plus(query)

# Test 1: html.duckduckgo.com
url1 = f"https://html.duckduckgo.com/html/?q={encoded}&kl=us-en"
print(f"Fetching: {url1}")
resp1 = session.get(url1, timeout=12)
print(f"Status: {resp1.status_code}")
print(f"Content length: {len(resp1.text)}")

# Save HTML to inspect
with open("ddg_debug.html", "w", encoding="utf-8") as f:
    f.write(resp1.text)
print("Saved to ddg_debug.html")

# Check what CSS classes exist
from bs4 import BeautifulSoup
soup = BeautifulSoup(resp1.text, "lxml")

# Check for .result class
results_class = soup.select(".result")
print(f"\n.result elements: {len(results_class)}")

# Check for other possible selectors
for sel in [".results_links", ".result__title", ".result__a", 
            ".web-result", ".nrn-react-div", "a.result__url",
            "h2.result__title", ".result__body", "article",
            ".results--main", "#links"]:
    found = soup.select(sel)
    print(f"  {sel}: {len(found)} elements")

# Print first 3000 chars of text content to see structure
text = soup.get_text()[:3000]
print(f"\nFirst 3000 chars of page text:")
print(text[:2000])
