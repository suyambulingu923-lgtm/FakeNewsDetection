"""
services/verdict_engine.py
===========================
Evidence-based AI verdict engine.

Takes collected internet search evidence and asks Gemini (primary) or Groq
(fallback) to analyze it and produce a structured, evidence-based verdict.

CRITICAL RULES enforced by prompting:
- AI must ONLY cite evidence from the provided search results
- AI must NEVER fabricate URLs, headlines, quotes, or statistics
- Missing evidence → UNVERIFIED, NOT FALSE
- Only classify FALSE when evidence directly CONTRADICTS the claim

Verdict levels:
  VERIFIED_TRUE     — Strong credible evidence supports the claim
  LIKELY_TRUE       — Evidence leans true, not fully complete
  UNVERIFIED        — Insufficient evidence to decide
  LIKELY_FALSE      — Evidence leans against the claim
  FALSE             — Strong evidence directly contradicts the claim
  SATIRE_MISLEADING — Content is distorted, satirical, or misleading
"""

import json
from datetime import datetime, timezone

from services.news_api import call_api_json

# ── Verdict constants ─────────────────────────────────────────────
VERDICT_VERIFIED_TRUE     = "VERIFIED_TRUE"
VERDICT_LIKELY_TRUE       = "LIKELY_TRUE"
VERDICT_UNVERIFIED        = "UNVERIFIED"
VERDICT_LIKELY_FALSE      = "LIKELY_FALSE"
VERDICT_FALSE             = "FALSE"
VERDICT_SATIRE_MISLEADING = "SATIRE_MISLEADING"

ALL_VERDICTS = {
    VERDICT_VERIFIED_TRUE, VERDICT_LIKELY_TRUE,
    VERDICT_UNVERIFIED, VERDICT_LIKELY_FALSE,
    VERDICT_FALSE, VERDICT_SATIRE_MISLEADING,
}

# ── System prompt ─────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are a professional, rigorous fact-checker. You receive:
1. A news claim submitted by a user.
2. Real internet search results (titles, snippets, body text, source domains) collected RIGHT NOW from the internet.

Your job is to analyze the EVIDENCE and return a structured JSON verdict.

## CRITICAL RULES — READ CAREFULLY

### DO NOT:
- Fabricate, invent, or guess any URL, headline, quote, date, or statistic
- Use your internal training knowledge as the PRIMARY basis for your verdict
- Call a claim FALSE just because you do not remember it
- Call a claim FALSE just because search results are incomplete
- Assume breaking news or recent events are fake because evidence is limited
- Give a HIGH confidence score when evidence is weak or missing

### DO:
- Base your verdict ONLY on the evidence provided in the search results
- Distinguish between "no evidence found" (→ UNVERIFIED) and "evidence contradicts claim" (→ LIKELY_FALSE or FALSE)
- Account for whether the event is recent/breaking (less evidence is expected)
- Identify whether sources are original reporting or copies of each other
- Give higher weight to: official sources, established news organizations, primary documents
- Give lower weight to: social media, blogs, anonymous posts, aggregator sites

## VERDICT LEVELS

Use EXACTLY one of these verdict strings:

- **VERIFIED_TRUE**: Multiple credible independent sources confirm the claim. Strong evidence.
- **LIKELY_TRUE**: Available evidence supports the claim but verification is incomplete.
- **UNVERIFIED**: Insufficient reliable evidence to determine truth or falsity. Use this when:
  - Search results are sparse or incomplete
  - The event appears recent/breaking
  - Only one source was found
  - Sources are low-quality
  - You cannot confidently decide either way
- **LIKELY_FALSE**: Evidence from credible sources suggests the claim is probably wrong.
- **FALSE**: Multiple credible sources directly CONTRADICT the claim with strong evidence.
- **SATIRE_MISLEADING**: The claim may be based on something real but is distorted, satirical, out-of-context, or deliberately misleading.

## CONFIDENCE SCORE

Score from 0–100 based on:
- Number of independent, credible sources confirming/denying
- Source trust level (official > reputable news > general news > blogs)
- Recency of evidence relative to when the event supposedly occurred
- Agreement between independent sources

Do NOT give high confidence (>70) when:
- Only one source was found
- Search returned no results
- All sources are low-trust (blogs, social media)
- Evidence is indirect or tangential

## OUTPUT FORMAT

Return ONLY valid JSON — no markdown, no text outside the JSON:

{
  "verdict": "VERIFIED_TRUE|LIKELY_TRUE|UNVERIFIED|LIKELY_FALSE|FALSE|SATIRE_MISLEADING",
  "confidence": 75,
  "claim_summary": "One-sentence summary of what was claimed",
  "verdict_explanation": "Clear, concise explanation of why this verdict was reached",
  "evidence_summary": "Summary of what the search results actually showed",
  "supporting_points": [
    "Point 1 from evidence",
    "Point 2 from evidence"
  ],
  "contradicting_points": [
    "Contradicting point 1 (if any)"
  ],
  "sources_checked": [
    {
      "name": "Source name (domain or outlet name)",
      "url": "URL or null if not confirmed",
      "headline": "Article title from search result",
      "date": "Publication date if visible or null",
      "trust_level": "HIGH|MEDIUM|LOW",
      "relevance": "How this source relates to the claim",
      "supports_claim": true
    }
  ],
  "is_breaking_news": false,
  "date_assessment": "Assessment of date relevance (e.g., 'Claim appears to be recent', 'Old news being recirculated')",
  "important_caveats": "Any important limitations of this verification",
  "primary_source_found": false,
  "ai_interpretation_note": "Brief note on what the AI inferred vs what was directly in sources"
}"""


def _build_evidence_text(search_data: dict) -> str:
    """Format search results into clean evidence text for the AI prompt."""
    results = search_data.get("results", [])
    if not results:
        return "NO SEARCH RESULTS WERE FOUND for this claim."

    lines = [
        f"Search performed at: {search_data.get('search_timestamp', 'Unknown')}",
        f"Total results found: {len(results)}",
        f"High-trust sources found: {search_data.get('high_trust_count', 0)}",
        f"Search queries used: {', '.join(repr(q) for q in search_data.get('queries_used', []))}",
        "",
        "=" * 60,
        "SEARCH RESULTS:",
        "=" * 60,
    ]

    for i, r in enumerate(results, 1):
        lines.append(f"\n[RESULT {i}]")
        lines.append(f"  Domain:      {r.get('domain', 'unknown')}")
        lines.append(f"  Trust Level: {r.get('trust_level', 'MEDIUM')}")
        lines.append(f"  Title:       {r.get('title', '')[:200]}")
        lines.append(f"  URL:         {r.get('url', '')}")
        lines.append(f"  Snippet:     {r.get('snippet', '')[:300]}")
        body = r.get("body_text", "")
        if body:
            lines.append(f"  Content:     {body[:800]}")

    return "\n".join(lines)


def analyze_evidence(claim_text: str, search_data: dict) -> dict:
    """
    Send collected internet evidence to AI for analysis.

    Args:
        claim_text:  Original user claim text.
        search_data: Output from internet_search.search_claim().

    Returns:
        Structured dict with verdict, confidence, evidence, sources.

    Raises:
        RuntimeError: If both Gemini and Groq fail.
    """
    evidence_text = _build_evidence_text(search_data)
    search_succeeded = search_data.get("search_executed", False) and bool(search_data.get("results"))

    user_content = f"""CLAIM TO VERIFY:
---
{claim_text[:3000]}
---

INTERNET SEARCH EVIDENCE (collected {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}):
---
{evidence_text}
---

INSTRUCTIONS:
- Analyze ONLY the evidence above
- Do NOT use your internal training knowledge as primary evidence
- If search found no results → verdict must be UNVERIFIED
- If evidence is sparse → use UNVERIFIED or LIKELY_TRUE/LIKELY_FALSE with low confidence
- Never fabricate sources not present in the search results above
- Return ONLY the JSON structure specified in your system instructions"""

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        result = call_api_json(messages, temperature=0.1, max_tokens=2500)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"AI returned non-JSON response: {exc}")

    # ── Validate and sanitize the AI response ────────────────────
    verdict = result.get("verdict", "").upper()
    if verdict not in ALL_VERDICTS:
        # Fallback: if search failed → UNVERIFIED
        verdict = VERDICT_UNVERIFIED
    result["verdict"] = verdict

    # Clamp confidence to 0-100
    confidence = result.get("confidence", 50)
    try:
        confidence = max(0, min(100, int(confidence)))
    except (TypeError, ValueError):
        confidence = 50

    # If no search results, cap confidence at 30 and force UNVERIFIED
    if not search_succeeded:
        verdict = VERDICT_UNVERIFIED
        confidence = min(confidence, 25)
        result["verdict"] = verdict
        result["important_caveats"] = (
            "Internet search returned no results. "
            "This claim could not be verified online. "
            "No classification of true/false was made."
        )

    result["confidence"] = confidence

    # Validate sources — strip any that have non-http URLs
    sources = result.get("sources_checked", [])
    valid_sources = []
    for s in sources:
        url = s.get("url")
        if url and isinstance(url, str) and url.startswith("http"):
            # Cross-reference: URL should match a domain from our search results
            known_domains = {r.get("domain", "") for r in search_data.get("results", [])}
            try:
                s_domain = urllib.parse.urlparse(url).netloc.lower().lstrip("www.")
            except Exception:
                s_domain = ""
            # Accept if domain matches OR if url is null
            if s_domain and any(s_domain in kd or kd in s_domain for kd in known_domains):
                valid_sources.append(s)
            else:
                # Keep source info but null the URL (might be hallucinated)
                s["url"] = None
                valid_sources.append(s)
        else:
            s["url"] = None
            valid_sources.append(s)
    result["sources_checked"] = valid_sources[:8]  # Cap at 8

    result["_search_result_count"] = len(search_data.get("results", []))
    result["_search_timestamp"]    = search_data.get("search_timestamp", "")

    return result


# Need urllib for domain validation in analyze_evidence
import urllib.parse
