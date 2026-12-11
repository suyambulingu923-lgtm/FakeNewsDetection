"""
services/source_search.py
=========================
STAGE 1 — Source Search

Uses Gemini (primary) or Groq (secondary fallback) to search AI knowledge
and find the strongest possible original news source for the submitted claim.

API priority is handled transparently by services/news_api.py:
  Gemini → Groq fallback
"""

from services.news_api import call_api_json


STAGE1_SYSTEM = """You are a professional news fact-checker with access to comprehensive knowledge of world news up to your training cutoff, plus the ability to reason about news claims.

Your job is to search your knowledge for real news articles that match the user's submitted claim.

You must respond with ONLY valid JSON — no markdown, no explanation outside the JSON.

The JSON must follow this exact structure:
{
  "claim_summary": "One sentence summarizing the core claim",
  "search_queries": ["query1", "query2", "query3"],
  "candidate_sources": [
    {
      "source_name": "Reuters",
      "title": "Exact or close article title",
      "url": "https://exact-url-if-known.com/article OR null",
      "published_date": "YYYY-MM-DD or approximate like 2026-10 or null",
      "description": "Brief description of what the article says",
      "relevance_score": 0.92,
      "supports_claim": true,
      "confidence": "HIGH|MEDIUM|LOW"
    }
  ],
  "claim_found_in_knowledge": true,
  "knowledge_assessment": "Brief honest assessment of whether this claim is known to be true/false/uncertain"
}

Rules:
- Only include candidate_sources where you are genuinely confident the article exists.
- If you are not certain of the exact URL, set url to null.
- relevance_score is 0.0 to 1.0 measuring how well the article matches the claim.
- supports_claim must be strictly true or false — not "maybe".
- If you find no matching source, return an empty candidate_sources array.
- Be conservative: it is better to return null url than to guess.
- Include up to 5 candidate sources, sorted by relevance_score descending."""


def search_for_source(news_text: str) -> dict:
    """
    Stage 1: Ask the AI (Gemini primary, Groq fallback) to search its training knowledge
    and identify the strongest candidate news sources matching the submitted claim.

    Args:
        news_text: The raw news claim text submitted by the user (max 3000 chars used).

    Returns:
        dict: Parsed JSON response containing candidate_sources and knowledge_assessment.

    Raises:
        RuntimeError: If both Gemini and Groq fail.
        json.JSONDecodeError: If the model returns non-JSON output.
    """
    messages = [
        {"role": "system", "content": STAGE1_SYSTEM},
        {
            "role": "user",
            "content": (
                "Search for news articles matching this submitted claim:\n\n"
                "---\n"
                f"{news_text[:3000]}\n"
                "---\n\n"
                "Find real news sources that report on this exact event or claim.\n"
                "Return your response as valid JSON only."
            ),
        },
    ]

    result = call_api_json(messages, temperature=0.05, max_tokens=1500)
    return result
