"""
services/source_validator.py
============================
STAGE 2 — Independent Source Validation

Takes the best candidate source from Stage 1 and performs an independent
second-pass verification using Gemini (primary) or Groq (secondary fallback).

API priority is handled transparently by services/news_api.py:
  Gemini → Groq fallback
"""

import urllib.parse
from config import Config
from services.news_api import call_api_json


STAGE2_SYSTEM = """You are a senior news verification specialist performing an independent second-stage fact check.

You have been given:
1. The original news claim submitted by a user.
2. A candidate source identified in Stage 1.

Your job is to independently verify this claim from a different angle by:
- Checking whether the claim is consistent with well-known, verifiable facts.
- Searching for at least one additional independent source that confirms the same event.
- Assessing whether the candidate source genuinely supports the claim.

You must respond with ONLY valid JSON — no markdown, no extra text.

The JSON must follow this exact structure:
{
  "claim_genuinely_supported": true,
  "verification_confidence": "HIGH|MEDIUM|LOW|NONE",
  "primary_source_valid": true,
  "primary_source_assessment": "Brief assessment of whether the primary candidate genuinely supports the claim",
  "supporting_sources": [
    {
      "source_name": "BBC",
      "title": "Exact or close article title",
      "url": "https://exact-url-if-known.com/article OR null",
      "published_date": "YYYY-MM-DD or null",
      "description": "What this article says about the event",
      "confidence": "HIGH|MEDIUM|LOW"
    }
  ],
  "final_verdict": "VERIFIED|NOT_VERIFIED",
  "verdict_reason": "Clear explanation of why the verdict was reached",
  "is_known_misinformation": false,
  "misinformation_notes": "Any known fact-check findings about this specific claim, or null"
}

Rules:
- final_verdict must be VERIFIED only when the claim is genuinely confirmed by known news reporting.
- If ANY doubt exists about the primary source's validity, set final_verdict to NOT_VERIFIED.
- supporting_sources should be independent — not the same source as Stage 1's primary source.
- If you cannot find a second source, you may still return VERIFIED but with LOW confidence and note it.
- Be conservative: fabricated/satirical/misleading claims should always return NOT_VERIFIED.
- Set url to null if you are not certain of the exact URL.
- Do not hallucinate sources."""


def validate_source(claim: str, primary_candidate: dict) -> dict:
    """
    Stage 2: Perform independent validation of the primary candidate source.

    Uses Gemini (primary) with automatic Groq fallback to cross-verify the claim
    from a second, independent angle.

    Args:
        claim:             The original user-submitted news text (max 2000 chars used).
        primary_candidate: Best candidate dict returned by Stage 1 source_search.

    Returns:
        dict: Parsed JSON with final_verdict (VERIFIED | NOT_VERIFIED) and details.

    Raises:
        RuntimeError: If both Gemini and Groq fail.
        json.JSONDecodeError: If the model returns non-JSON output.
    """
    candidate_summary = (
        f"Source Name: {primary_candidate.get('source_name', 'Unknown')}\n"
        f"Article Title: {primary_candidate.get('title', 'Unknown')}\n"
        f"URL: {primary_candidate.get('url', 'null')}\n"
        f"Published: {primary_candidate.get('published_date', 'Unknown')}\n"
        f"Description: {primary_candidate.get('description', '')}\n"
        f"Stage 1 Relevance Score: {primary_candidate.get('relevance_score', 0)}\n"
        f"Stage 1 Confidence: {primary_candidate.get('confidence', 'LOW')}"
    )

    messages = [
        {"role": "system", "content": STAGE2_SYSTEM},
        {
            "role": "user",
            "content": (
                "Original user claim:\n"
                "---\n"
                f"{claim[:2000]}\n"
                "---\n\n"
                "Stage 1 primary candidate source:\n"
                f"{candidate_summary}\n\n"
                "Now perform independent Stage 2 verification:\n"
                "1. Does the primary candidate genuinely support this exact claim?\n"
                "2. Find at least one additional independent source confirming the same event.\n"
                "3. Determine final verdict: VERIFIED or NOT_VERIFIED.\n\n"
                "Return ONLY valid JSON."
            ),
        },
    ]

    result = call_api_json(messages, temperature=0.05, max_tokens=1500)
    return result


# ─────────────────────────────────────────────────────────────────
#  URL VALIDATION HELPERS
# ─────────────────────────────────────────────────────────────────

def is_valid_https_url(url: str) -> bool:
    """
    Strict URL validation — URL must start with http:// or https://
    and have a syntactically valid domain containing a dot.

    Returns False for None, empty strings, or malformed URLs.
    """
    if not url or not isinstance(url, str):
        return False
    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return False
    try:
        parsed = urllib.parse.urlparse(url)
        return bool(parsed.scheme and parsed.netloc and "." in parsed.netloc)
    except Exception:
        return False


def is_trusted_domain(url: str, trusted_domains: list) -> bool:
    """
    Check whether the URL's domain (or a subdomain) is in the trusted domains list.

    Args:
        url:            Full URL string to check.
        trusted_domains: List of trusted domain strings (e.g. ["reuters.com", "bbc.com"]).

    Returns:
        True if the URL belongs to a trusted domain, False otherwise.
    """
    if not url:
        return False
    try:
        parsed = urllib.parse.urlparse(url)
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        for domain in trusted_domains:
            if netloc == domain.lower() or netloc.endswith("." + domain.lower()):
                return True
        return False
    except Exception:
        return False
