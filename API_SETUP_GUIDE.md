# 🔌 API Connectivity & Verified-News Validation Setup Guide

> **AI-Powered News Analysis and Trust Verification System** — Complete guide to environment configuration, API connectivity validation, trusted-source verification workflow, and REST endpoints.

---

## 📋 Table of Contents

1. [Workflow Pipeline](#workflow-pipeline)
2. [API Connectivity & Source Validation Rules](#api-connectivity--source-validation-rules)
3. [Trusted-Source Logic](#trusted-source-logic)
4. [Separation of Model Prediction vs Source Verification](#separation-of-model-prediction-vs-source-verification)
5. [11-Point Clean Result Card](#11-point-clean-result-card)
6. [Environment Variables & Security](#environment-variables--security)
7. [REST API Endpoints Reference](#rest-api-endpoints-reference)

---

## Workflow Pipeline

The system executes a transparent, verifiable validation workflow:

```text
User enters/submits news (Text / Headline / URL)
        ↓
News/API request execution
        ↓
API connectivity check (HTTP Status & Network Health)
        ↓
API successfully returns article?
        ├── YES ──► Extract: Title, Description, Publisher, Date, Article URL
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

## API Connectivity & Source Validation Rules

The application explicitly displays API connection status badges:

- 🟢 **API Connected**: Successful network response from configured news search engines.
- 🔴 **API Connection Failed**: Displayed when API request fails (401/403 auth error, 429 rate limit, network failure, or timeout). Articles are **never** displayed as verified if the API request failed.
- 🟢 **Article Retrieved**: Article title, content excerpt, publisher, date, and valid URL were retrieved.
- 🔴 **Fetch Failed**: No matching article was returned.

---

## Trusted-Source Logic

The system maintains a configurable trusted-source list (`AUTHORITATIVE_SOURCES`):

```text
Configured Trusted Sources:
- BBC / BBC News
- Reuters
- Associated Press / AP News
- The Guardian
- The New York Times / Washington Post / Wall Street Journal / Bloomberg / Financial Times
- Agence France-Presse (AFP)
- The Hindu / NDTV / The Indian Express / Times of India / Press Trust of India (PTI) / ANI
- Global Fact Checkers: Snopes, PolitiFact, FactCheck.org, Alt News, Boom Live, Full Fact
- Official Government TLDs (.gov, .gov.in, .nic.in, .edu, .org, PIB)
```

### Source Status Classification:
1. **`🟢 Trusted Source ✓`**: Returned publisher/domain matches the project's configured trusted-source list.
2. **`🟡 Source Retrieved – Not Independently Verified`**: Article was successfully retrieved with a valid URL, but the publisher is not on the primary trusted list. (The system does NOT automatically label it as fake).
3. **`🔴 Invalid/Missing Source URL`**: API failed or no valid source URL was returned.

---

## Separation of Model Prediction vs Source Verification

The system strictly distinguishes **source verification** from **truth verification** and **ML model prediction**:

```text
MODEL RESULT
Prediction: REAL / FAKE
Confidence: XX%

SOURCE VALIDATION
API Status: Connected ✓ (🟢 API Connected)
Article Retrieved: Yes ✓ (🟢 Article Retrieved)
Source: Reuters
Source Status: Trusted Source ✓ (🟢 Trusted Source)

EVIDENCE
Original Article: [Open Original Article]
```

*Crucial Principle: The system never claims an article is factually true merely because an API returned it, nor does it override the ML model's prediction simply because an article came from an API.*

---

## 11-Point Clean Result Card

Every analysis result outputs a clean 11-point verification card:

1. **News headline**: Extracted or submitted headline.
2. **News summary/content**: AI-generated neutral story overview.
3. **Publisher**: Identified publisher name.
4. **Publication date**: Published date or date verified.
5. **API connection status**: `🟢 API Connected` or `🔴 API Connection Failed`.
6. **Fetch status**: `🟢 Article Retrieved` or `🔴 Fetch Failed`.
7. **Source verification status**: `🟢 Trusted Source`, `🟡 Source Retrieved – Not Independently Verified`, or `🔴 Invalid/Missing Source URL`.
8. **Model prediction**: `REAL` or `FAKE`.
9. **Model confidence**: Confidence percentage (e.g. `92%`).
10. **Evidence/source URL**: Valid article URL.
11. **Open Original Article button**: Direct link opening the original article in a new browser tab (`target="_blank"`).

---

## Environment Variables & Security

Configure keys in `.env` at project root:

```env
# AI Summarizer
GROQ_API_KEY=gsk_your_key_here

# Primary News Search
GNEWS_API_KEY=your_gnews_key_here

# Fact Check Database
GOOGLE_FACTCHECK_API_KEY=your_factcheck_key_here

# Secondary News Search
NEWS_API_KEY=your_news_key_here
```

*Security: API keys remain 100% server-side in Python backend code. They are never rendered in HTML templates or browser JS.*

---

## REST API Endpoints Reference

### 1. Prediction & Verification Endpoint
- `POST /api/predict`
- Returns full JSON body including `source_validation`, `api_status`, `fetch_status`, `source_status`, `original_article_url`, `assessment`, `confidence_level`, `trust_score`, `claim_analysis`, and `sources`.

### 2. Fact-Check Endpoint (No ML Model)
- `POST /api/fact-check`
- Returns lightweight JSON body with full `source_validation` workflow details.
