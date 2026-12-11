import urllib.parse
import xml.etree.ElementTree as ET
import requests

query = "India won T20 World Cup 2024"
url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

r = requests.get(url, headers=headers, timeout=10)
print(f"Status: {r.status_code}")
if r.status_code == 200:
    root = ET.fromstring(r.text)
    items = root.findall(".//item")
    print(f"Found {len(items)} news items:")
    for item in items[:5]:
        title = item.findtext("title", "")
        link = item.findtext("link", "")
        pub_date = item.findtext("pubDate", "")
        source = item.find("source").text if item.find("source") is not None else ""
        print(f" - [{source}] {title[:60]} ({pub_date})")
