# News Truth Verification System

A full-stack web project called **News Truth Checker** that verifies whether a user-submitted news claim or article is supported by current third-party news sources.

> **Note**: This application uses **zero Machine Learning libraries** (No scikit-learn, TensorFlow, PyTorch, pandas, or local ML models). Verification is powered exclusively by rule-based claim extraction, third-party news search APIs, and publisher domain verification algorithms.

---

## 🚀 Features

- **Rule-Based Claim Extraction**: Cleans raw news statements, strips noise phrases (*"Breaking news"*, *"According to reports"*), filters stopwords, and extracts targeted search queries.
- **Third-Party News API Integration**: Connects with live news search APIs (e.g. NewsAPI.org, GNews API, or custom search endpoints) using Python `requests`.
- **Publisher Domain Credibility Verification**: Cross-references article domains against a configurable registry of trusted news organizations (*Reuters, AP News, BBC, NYTimes, Guardian, Bloomberg, etc.*).
- **Text Similarity & Relevance Engine**: Calculates keyword token overlap (Jaccard) and sequence matching (`difflib`) to verify whether an article actually supports the submitted claim.
- **Dual Verdict Outcomes**:
  - **`RIGHT` ✓**: Verified match found from a credible source. Displays source name, article title, publication date, clickable original URL link, and button to open the actual news article. Displays up to 3 matching sources if multiple exist.
  - **`WRONG / NOT VERIFIED` ✕**: No reliable matching article found. Displays an animated dark/red warning modal popup. **Never fabricates URLs or fake links**.
- **Dark Glassmorphism UI**: High-end cybersecurity/news intelligence web dashboard built with pure HTML5, CSS3, and Vanilla JavaScript.
- **Built-in Demo Mode**: Includes a comprehensive local demo mode (`DEMO_MODE=true`) for testing verified and unverified claims out of the box without requiring an external API key.

---

## 📁 Project Folder Structure

```text
news-truth-checker/
│
├── app.py                  # Main Flask web application & REST API
├── config.py               # Application configuration & trusted domain list
├── requirements.txt        # Lightweight dependencies (No ML packages)
├── .env                    # Active environment variables (API keys)
├── .env.example            # Environment configuration template
├── README.md               # Detailed system documentation
│
├── services/
│   ├── __init__.py
│   ├── news_api.py         # Third-party news search API client & Demo handler
│   └── news_checker.py     # Rule-based claim extraction & verification logic
│
├── templates/
│   └── index.html          # Semantic HTML5 dashboard interface
│
├── static/
│   ├── css/
│   │   └── style.css       # Dark glassmorphic responsive CSS styling
│   └── js/
│       └── app.js          # Vanilla JavaScript controller (Fetch API)
│
└── tests/
    └── test_api.py         # Unit & API integration test suite
```

---

## 🛠️ Installation & Quick Start

### 1. Prerequisites
- Python 3.9+ installed on your system.

### 2. Navigate to Project Directory
```bash
cd news-truth-checker
```

### 3. Create & Activate Virtual Environment
```bash
# On Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1

# On macOS/Linux:
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Environment Configuration
Create or edit your `.env` file:
```ini
NEWS_API_KEY=your_news_api_key_here
NEWS_API_URL=https://newsapi.org/v2/everything
NEWS_API_PROVIDER=newsapi
DEMO_MODE=true
```

> **Note**: If `NEWS_API_KEY` is left blank, the application automatically defaults to `DEMO_MODE=true` so you can test sample real and fake claims immediately.

### 6. Run the Flask Web Application
```bash
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## 🧪 Running Unit & Integration Tests

Run the test suite to verify API endpoints, claim extraction, and verification logic:
```bash
python -m unittest tests/test_api.py
```

---

## 🔄 How the News Verification Pipeline Works

```text
User Submits News Claim
       │
       ▼
Flask POST /api/check-news
       │
       ▼
Rule-Based Claim Extraction (Clean text, remove noise/stopwords, build 5-8 word search query)
       │
       ▼
Third-Party News API Search (Query external news API / Demo mock engine)
       │
       ▼
Article Relevance Scoring (Token overlap + SequenceMatcher + Number check)
       │
       ▼
Domain Credibility Check (Compare article domain against TRUSTED_DOMAINS list)
       │
       ▼
       ├── [Match Found & Trusted Domain?] ──► RIGHT ✓ (Display Source + "Open Original News" button)
       │
       └── [No Match / Untrusted Domain?] ──► WRONG / NOT VERIFIED ✕ (Display Warning Modal)
```

---

## 📡 API Specification

### Endpoint: `POST /api/check-news`

#### Request JSON:
```json
{
  "text": "India has won the 2026 Cricket World Cup.",
  "url": "https://www.reuters.com/sports/cricket/"
}
```

#### Verified Response (`RIGHT`):
```json
{
  "success": true,
  "status": "RIGHT",
  "message": "News verified",
  "source": {
    "name": "Reuters",
    "title": "India Wins 2026 ICC Cricket World Cup Title in Thrilling Final",
    "url": "https://www.reuters.com/sports/cricket/india-wins-2026-cricket-world-cup-final-2026-10-04/",
    "published_at": "2026-10-04"
  },
  "matched_sources": [
    {
      "name": "Reuters",
      "title": "India Wins 2026 ICC Cricket World Cup Title in Thrilling Final",
      "url": "https://www.reuters.com/sports/cricket/india-wins-2026-cricket-world-cup-final-2026-10-04/",
      "published_at": "2026-10-04"
    },
    {
      "name": "BBC Sport",
      "title": "India Crowned World Champions in 2026 Cricket Final",
      "url": "https://www.bbc.com/sport/cricket/india-world-cup-champions-2026",
      "published_at": "2026-10-04"
    }
  ],
  "is_demo": true,
  "explanation": "Matching report confirmed by recognized news publisher (Reuters)."
}
```

#### Unverified Response (`WRONG / NOT VERIFIED`):
```json
{
  "success": true,
  "status": "WRONG",
  "message": "News could not be verified",
  "source": null,
  "matched_sources": [],
  "is_demo": true,
  "explanation": "No matching news reports were found in available news sources."
}
```

---

## 🔌 How to Swap the News API Provider

To switch to another third-party API (such as GNews, Bing News Search, or SerpApi):

1. Edit `services/news_api.py` inside `search_third_party_news_api()` to format request query parameters for your target API endpoint.
2. Update `.env`:
   ```ini
   NEWS_API_KEY=your_new_provider_key
   NEWS_API_URL=https://gnews.io/api/v4/search
   NEWS_API_PROVIDER=gnews
   DEMO_MODE=false
   ```

---

## 🔒 Security Features

- **No Exposed API Keys**: Third-party API keys are stored strictly in server-side `.env` files.
- **Input Validation**: Text length is capped (`MAX_TEXT_LENGTH=10000`), preventing payload overload attacks.
- **HTML Escaping**: User content and external article titles are sanitized before DOM insertion to prevent XSS.
- **Safe Link Handling**: External source links open with `target="_blank" rel="noopener noreferrer"`.
- **No Fabricated URLs**: The system never generates fake links when a source is not found.

---

## ⚖️ Important Disclaimer

This application is a **News Verification Tool**, designed to check whether news claims match published reports from recognized news publishers. 

- **RIGHT**: Indicates that the submitted claim matches a reported news article from a recognized publisher.
- **WRONG / NOT VERIFIED**: Indicates that no matching news report was found in indexed news sources. It does not mathematically prove an unindexed or breaking local event is false, but advises user caution.
