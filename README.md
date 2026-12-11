# 📰 News Analysis & Verified-News Validation System

> An advanced AI platform featuring a complete **API Connectivity & Verified-News Validation Workflow**, live multi-source evidence retrieval, trusted-source validation, and Explainable AI (XAI) fake-news classification.

---

## 📌 Project Overview

This platform implements a robust verification pipeline:

```text
User enters/submits news (Text / Headline / URL)
        ↓
News/API request execution
        ↓
API connectivity check (HTTP Status & Network Health)
        ↓
API successfully returns article?
        ├── YES ──► Extract: Title, Summary, Publisher, Date, Article URL
        │           ↓
        │           Validate source URL format
        │           ↓
        │           Determine whether source is on configured trusted-source list
        │           ├── MATCH ──► "🟢 Trusted Source ✓"
        │           └── NO MATCH ──► "🟡 Source Retrieved – Not Independently Verified"
        │           ↓
        │           Display article + clickable [Open Original Article] button
        │
        └── NO ───► Display "🔴 API Connection Failed ✗" / "🔴 Invalid/Missing Source URL"
```

---

## 🌟 Key Features & Workflow Validation

1. **Explicit API Connectivity Check**:
   - Displays clear connection status: `🟢 API Connected` vs `🔴 API Connection Failed`.
   - Handles network failures, auth errors (401/403), rate limits (429), timeouts, and empty responses gracefully without crashing.
   - Strictly keeps API keys server-side (`.env`).

2. **Article Extraction & Source Link Validation**:
   - Validates returned source URLs.
   - Displays clickable **Open Original Article** button linking directly to the real returned URL (`target="_blank"`).
   - Never fabricates URLs or evidence.

3. **Configurable Trusted-Source Logic**:
   - Matches publisher/domain against configured trusted sources (BBC, Reuters, AP, NYT, The Guardian, The Hindu, NDTV, PTI, Snopes, PolitiFact, FactCheck.org, official `.gov` domains).
   - Labels matching sources as **`🟢 Trusted Source ✓`**.
   - Labels unlisted retrieved sources as **`🟡 Source Retrieved – Not Independently Verified`** (does not automatically call them fake).

4. **Strict Separation of Source Validation vs Truth Verification vs Model Prediction**:
   - **MODEL RESULT**: Prediction (`REAL` / `FAKE`) + Confidence (`XX%`).
   - **SOURCE VALIDATION**: API Status + Article Fetch Status + Publisher + Source Status.
   - **EVIDENCE**: Direct clickable **Open Original Article** button.
   - **OVERALL CREDIBILITY**: 5-Tier assessment (`Supported by evidence`, `Partially supported`, `Unverified`, `Contradicted by evidence`, `Satire or opinion`).

5. **11-Point Clean Result Card**:
   - Headline, Summary, Publisher, Published Date, API Status, Fetch Status, Source Verification Status, Model Prediction, Model Confidence, Source URL, and Open Original Article Action Button.

---

## 📁 Directory Structure

```
FAKE_NEWS_DETECTION/
├── services/
│   ├── news_api.py                 # Multi-source fetcher & API connectivity checker
│   ├── verification_engine.py      # Core orchestrator, trusted-source & 11-point card logic
│   ├── ai_analyzer.py              # Groq LLM & heuristic fallback AI news analysis
│   ├── claim_extractor.py          # Entity extraction & search query generator
│   ├── fact_check_api.py           # Google Fact Check Tools API integration
│   └── url_fetcher.py              # SSRF-safe URL content fetcher
├── utils/
│   ├── api_verifier.py             # External API verifier & caching manager
│   ├── preprocessor.py             # NLP text cleaner & vectorizer helper
│   └── helpers.py                  # Data loading utilities
├── templates/
│   ├── base.html                   # App layout base template
│   ├── home.html                   # Input page for headline, text, or URL
│   ├── result.html                 # 11-point result card & evidence dashboard
│   ├── api_status.html             # Live API health dashboard
│   ├── model_info.html             # ML model metrics & XAI analysis
│   └── about.html                  # Project & research background
├── tests/
│   └── test_pipeline.py            # Unit & integration test suite
├── app.py                          # Flask web server & REST API
├── predict.py                      # ML classifier inference engine
├── run_tests.py                    # Multi-category benchmark test runner
├── API_SETUP_GUIDE.md              # Connectivity & source validation guide
├── requirements.txt                # Dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
```env
GROQ_API_KEY=gsk_your_groq_key_here
GNEWS_API_KEY=your_gnews_key_here
GOOGLE_FACTCHECK_API_KEY=your_google_factcheck_key_here
NEWS_API_KEY=your_news_key_here
```

### 3. Run Web Application
```bash
python app.py
```
Open **http://127.0.0.1:8080** in your browser.

---

## 🧪 Automated Testing

Run complete unit and integration test suite:
```bash
python -m unittest tests/test_pipeline.py
```
