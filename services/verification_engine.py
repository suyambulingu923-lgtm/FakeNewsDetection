"""
services/verification_engine.py
================================
Core orchestrator for live news analysis, fact-checking, and trust verification.

Pipeline:
  1. Safe URL fetching with SSRF protection (url_fetcher.py)
  2. Non-news input detection (claim_extractor.py)
  3. Dynamic claim & entity extraction (claim_extractor.py)
  4. Multi-source evidence collection (Google News RSS, GNews, FactCheckAPI)
  5. Authoritative Source Registry & multi-factor relevance scoring
  6. Evidence evaluation → 4-Tier Verdicts: VERIFIED, FALSE, MISLEADING, UNVERIFIED
  7. AI-Powered Analysis (Groq LLM + rule-based fallback)
  8. Trust Score (0–100) evidence-based confidence metric
"""

from __future__ import annotations
import re
from datetime import datetime, timezone

from services.claim_extractor import ClaimExtractor
from services.news_api import NewsAPI
from services.fact_check_api import FactCheckAPI
from services.url_fetcher import is_valid_url, fetch_url_content
from services.ai_analyzer import AIAnalyzer


# ── Authoritative Source Registry ─────────────────────────────────────────────
AUTHORITATIVE_SOURCES = {
    # International Tier 1
    'reuters', 'associated press', 'ap news', 'bbc', 'bbc news', 'bloomberg',
    'the new york times', 'washington post', 'the wall street journal', 'the guardian',
    'financial times', 'agence france-presse', 'afp',
    # Indian & Regional Major National Media
    'the hindu', 'ndtv', 'ndtv.com', 'the indian express', 'indian express',
    'times of india', 'the times of india', 'press trust of india', 'pti',
    'ptinews.com', 'ani', 'aninews.in', 'etv bharat', 'theprint', 'theprint.in',
    'livemint', 'mint', 'hindustan times', 'business standard', 'outlook india',
    'deccan herald', 'tribune india', 'pib', 'pib fact check',
    # Global & National Fact-Checkers
    'alt news', 'boom live', 'factcheck.org', 'snopes', 'politifact',
    'full fact', 'afp fact check', 'reuters fact check', 'factly',
}


# ── Fact-check rating categories ─────────────────────────────────────────────
_FALSE_RATINGS = [
    'false', 'fake', 'pants on fire', 'incorrect', 'misleading',
    'altered', 'fabricated', 'manipulated', 'no evidence', 'baseless',
    'inaccurate', 'unfounded', 'wrong', 'myth', 'debunked',
]
_TRUE_RATINGS = [
    'true', 'correct', 'accurate', 'confirmed', 'verified',
    'mostly true', 'mostly correct',
]


def _is_authoritative(publisher: str) -> bool:
    pub_clean = (publisher or '').lower().strip()
    if any(auth in pub_clean for auth in AUTHORITATIVE_SOURCES):
        return True
    if any(domain in pub_clean for domain in ['.gov', '.gov.in', '.nic.in', '.edu', '.org']):
        return True
    return False


def _get_source_type(publisher: str, default_type: str = 'News Organization') -> str:
    pub_clean = (publisher or '').lower().strip()
    fact_checkers = ['factcheck', 'snopes', 'politifact', 'alt news', 'boom live', 'full fact', 'afp fact check', 'factly']
    official_gov = ['.gov', '.gov.in', '.nic.in', 'pib', 'official statement', 'who', 'un', 'cdc', 'isro', 'nasa']

    if any(fc in pub_clean for fc in fact_checkers):
        return 'Fact-Checking Organization'
    if any(gov in pub_clean for gov in official_gov):
        return 'Official / Government Source'
    if _is_authoritative(publisher):
        return 'Established News Organization'
    return default_type


def _extract_keywords(text: str) -> list[str]:
    _STOP = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'has', 'have',
        'had', 'will', 'would', 'that', 'this', 'it', 'he', 'she', 'they',
        'we', 'you', 'said', 'says', 'been', 'be', 'not', 'no', 'as', 'into',
        'also', 'its', 'than', 'then', 'his', 'her', 'their', 'our', 'your',
        'who', 'which', 'whom', 'where', 'when', 'how', 'why',
    }
    words = re.findall(r'\b[A-Za-z]{3,}\b', text)
    return list({w.lower() for w in words if w.lower() not in _STOP})


def _relevance_score(article: dict, entities: dict, keywords: list[str]) -> float:
    """Calculates strict claim-relevance score (0.0 to 1.0) for an article."""
    title    = (article.get('title') or '').lower()
    desc     = (article.get('description') or '').lower()
    pub      = (article.get('publisher') or '').lower()
    combined = f"{title} {desc}"

    is_auth = _is_authoritative(pub)
    article['is_authoritative'] = is_auth

    if not keywords:
        return 0.0

    kw_hits = sum(1 for kw in keywords if kw in combined)
    overlap_ratio = kw_hits / max(1, len(keywords))

    if overlap_ratio < 0.20:
        return 0.10

    persons = entities.get('persons', [])
    locs    = entities.get('locations', [])
    orgs    = entities.get('organizations', [])
    actions = entities.get('actions', [])

    person_match = False
    if persons:
        for p in persons:
            p_parts = p.lower().split()
            if any(part in combined for part in p_parts if len(part) >= 3):
                person_match = True
                break
        if not person_match:
            return min(0.25, overlap_ratio * 0.4)

    loc_match = any(l.lower() in combined for l in locs if len(l) > 2) if locs else True
    org_match = any(o.lower() in combined for o in orgs if len(o) > 2) if orgs else True
    action_match = any(a.lower() in combined for a in actions if len(a) > 2) if actions else True

    entity_score = 0.0
    if persons:
        entity_score += 0.35 if person_match else 0.0
    if locs:
        entity_score += 0.25 if loc_match else 0.0
    if orgs:
        entity_score += 0.20 if org_match else 0.0
    if actions:
        entity_score += 0.20 if action_match else 0.0

    score = (0.50 * overlap_ratio) + (0.35 * entity_score)
    if is_auth and overlap_ratio >= 0.35:
        score += 0.15

    return min(1.0, round(score, 3))


class VerificationEngine:

    def __init__(self):
        self.extractor      = ClaimExtractor()
        self.news_api       = NewsAPI()
        self.fact_check_api = FactCheckAPI()
        self.ai_analyzer    = AIAnalyzer()

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def verify(self, text_or_url: str) -> dict:
        """
        Executes the full news analysis & trust verification pipeline.
        Returns a standardised result dict with verdict, evidence, and sources.
        """
        input_clean = text_or_url.strip()
        original_url = ""
        url_fetch_error = ""
        timestamp_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        today_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')

        # ── 1. URL Detection & Safe Retrieval ─────────────────────────────────
        if is_valid_url(input_clean):
            original_url = input_clean
            print(f"[VERIFICATION ENGINE] Detected URL input: {original_url}")
            fetched = fetch_url_content(original_url)

            if not fetched['success']:
                url_fetch_error = fetched['error']
                print(f"[VERIFICATION ENGINE] URL fetch error: {url_fetch_error}")
                text_to_analyze = original_url
            else:
                text_to_analyze = fetched['text']
                print(f"[VERIFICATION ENGINE] Fetched URL content ({len(text_to_analyze)} chars)")
        else:
            text_to_analyze = input_clean

        # ── 2. Short / empty input guard ──────────────────────────────────────
        if len(text_to_analyze.strip()) < 5:
            return self._build_empty_response(text_to_analyze, original_url,
                                              url_fetch_error, timestamp_str)

        # ── 3. Non-news relevance check ───────────────────────────────────────
        is_news, non_news_reason = self.extractor.is_news_claim(text_to_analyze)
        if not is_news:
            return self._build_non_news_response(text_to_analyze, non_news_reason,
                                                 timestamp_str)

        # ── 4. Extract claims, entities, search queries ───────────────────────
        claims   = self.extractor.extract_claims(text_to_analyze)
        entities = self.extractor.extract_entities(text_to_analyze)
        queries  = self.extractor.generate_search_queries(text_to_analyze)
        keywords = _extract_keywords(text_to_analyze)

        print(f"[VERIFICATION ENGINE] Claims: {claims[:2]}")
        print(f"[VERIFICATION ENGINE] Queries: {queries}")

        # ── 5. Multi-query search (news + fact checks) ────────────────────────
        all_news        = []
        all_fact_checks = []

        for idx, q in enumerate(queries, 1):
            news_res = self.news_api.search_news(q, max_results=6)
            if news_res.get('articles'):
                all_news.extend(news_res['articles'])

            fc_res = self.fact_check_api.search_claim(q)
            if fc_res.get('results'):
                all_fact_checks.extend(fc_res['results'])

            if len(all_news) >= 8 and idx >= 2:
                break

        # ── 6. De-duplicate & annotate sources ────────────────────────────────
        seen_urls = set()
        unique_news = []
        for art in all_news:
            u = art.get('url', '#')
            t = (art.get('title') or '').strip().lower()
            key = u if u != '#' else t
            if key and key not in seen_urls:
                seen_urls.add(key)
                art['date_accessed'] = today_str
                art['source_type']   = _get_source_type(art.get('publisher', ''))
                art['evidence_snippet'] = art.get('description') or art.get('title') or ''
                art['retrieved_status'] = 'Retrieved & Reviewed'
                unique_news.append(art)

        seen_fc = set()
        unique_fc = []
        for fc in all_fact_checks:
            u = fc.get('url', '#')
            key = u if u != '#' else fc.get('claim', '').strip().lower()
            if key and key not in seen_fc:
                seen_fc.add(key)
                fc['date_accessed'] = today_str
                fc['source_type']   = 'Fact-Checking Organization'
                fc['evidence_snippet'] = f"Rated '{fc.get('verdict')}' for claim: {fc.get('claim')}"
                fc['retrieved_status'] = 'Retrieved & Reviewed'
                fc_v = (fc.get('verdict') or '').lower()
                if any(r in fc_v for r in _FALSE_RATINGS):
                    fc['_support'] = 'contradict'
                    fc['relevance'] = f"Contradicts claim — {fc.get('publisher', 'Fact Checker')} rated as {fc.get('verdict')}."
                elif any(r in fc_v for r in _TRUE_RATINGS):
                    fc['_support'] = 'support'
                    fc['relevance'] = f"Supports claim — {fc.get('publisher', 'Fact Checker')} verified as {fc.get('verdict')}."
                else:
                    fc['_support'] = 'neutral'
                    fc['relevance'] = f"Evaluated claim — rated as {fc.get('verdict')} by {fc.get('publisher', 'Fact Checker')}."
                unique_fc.append(fc)

        # ── 7. Score relevance & classify support / contradiction ─────────────
        for art in unique_news:
            art['_relevance'] = _relevance_score(art, entities, keywords)

        unique_news.sort(key=lambda a: a.get('_relevance', 0.0), reverse=True)
        unique_news = self._annotate_articles(unique_news)

        relevant_news = [a for a in unique_news if a.get('_relevance', 0.0) >= 0.35]

        # ── 8. Evaluate evidence → verdict & trust score ──────────────────────
        verdict, trust_score, explanation, why_bullets = self._evaluate_evidence(
            unique_fc, relevant_news, entities, text_to_analyze
        )

        # Confidence level from trust score
        if trust_score >= 75:
            confidence_level = "High"
            confidence_explanation = "High confidence: Corroborated by multiple authoritative sources or confirmed by fact-checking organizations."
        elif trust_score >= 45:
            confidence_level = "Medium"
            confidence_explanation = "Medium confidence: Main claims partially corroborated, but full primary documentation is pending."
        else:
            confidence_level = "Low"
            confidence_explanation = "Low confidence: Insufficient reliable evidence available."

        # ── 9. Separate supporting vs contradicting evidence ──────────────────
        supporting_evidence = []
        contradicting_evidence = []

        for fc in unique_fc:
            if fc.get('_support') == 'contradict':
                contradicting_evidence.append(fc)
            else:
                supporting_evidence.append(fc)

        for art in relevant_news:
            if art.get('_support') == 'contradict':
                contradicting_evidence.append(art)
            else:
                supporting_evidence.append(art)

        all_sources = relevant_news + unique_fc

        # ── 10. Run AI Analyzer (Groq LLM + heuristic fallback) ──────────────
        ai_res = self.ai_analyzer.analyze_news(text_to_analyze, all_sources)

        # If AI detects non-news (only when Groq API is available)
        if ai_res.get('is_news_relevant') is False:
            return self._build_non_news_response(
                text_to_analyze,
                ai_res.get('non_news_reason', ''),
                timestamp_str
            )

        # Merge misleading indicators if verdict is FALSE
        if verdict == "FALSE" and not ai_res.get('misleading_indicators'):
            if why_bullets:
                ai_res['misleading_indicators'] = [
                    w for w in why_bullets
                    if 'FALSE' in w or 'misleading' in w.lower() or 'conflict' in w.lower()
                ]

        # ── 11. Build claim-level analysis ────────────────────────────────────
        claim_analysis = ai_res.get('claim_evaluations', [])
        if not claim_analysis:
            for c in claims[:4]:
                if verdict == "FALSE":
                    c_status = "FALSE"
                    c_reason = "Evidence or fact-check reports conflict with this assertion."
                elif verdict == "VERIFIED":
                    c_status = "VERIFIED"
                    c_reason = "Corroborated by retrieved news reports or official statements."
                elif verdict == "MISLEADING":
                    c_status = "MISLEADING"
                    c_reason = "Some aspects reported, but context or proof remains incomplete."
                else:
                    c_status = "UNVERIFIED"
                    c_reason = "Insufficient independent evidence to verify or reject this claim."

                claim_analysis.append({
                    'claim': c,
                    'status': c_status,
                    'reason': c_reason
                })

        # ── 12. Build final response ──────────────────────────────────────────
        return {
            # Meta
            'is_news_relevant': True,
            'non_news_reason': '',
            'analysis_timestamp': timestamp_str,
            'input_url': original_url,
            'url_fetch_error': url_fetch_error,
            'text_analyzed': text_to_analyze[:1000],

            # Verdict
            'verdict': verdict,
            'confidence_level': confidence_level,
            'confidence_explanation': confidence_explanation,
            'trust_score': trust_score,

            # Analysis
            'summary': ai_res.get('summary', explanation),
            'explanation': explanation,
            'why_result': why_bullets,
            'final_conclusion': ai_res.get('final_conclusion', explanation),

            # Claims & entities
            'claims': claims,
            'claim_analysis': claim_analysis,
            'entities': entities,
            'queries': queries,

            # AI analysis details
            'verifiable_facts': ai_res.get('verifiable_facts', []),
            'opinions_speculation': ai_res.get('opinions_speculation', []),
            'misleading_indicators': ai_res.get('misleading_indicators', []),
            'uncertainty_explanation': ai_res.get('uncertainty_explanation', ''),

            # Evidence & sources
            'sources': all_sources,
            'fact_checks': unique_fc,
            'news_articles': relevant_news,
            'supporting_evidence': supporting_evidence,
            'contradicting_evidence': contradicting_evidence,
        }

    # ── Helper: annotate articles ─────────────────────────────────────────────

    def _annotate_articles(self, articles: list[dict]) -> list[dict]:
        _neg_pattern = re.compile(
            r'\b(false|fake|hoax|denies|denied|refutes|rejected|misleading|untrue|no evidence|busted|debunked|myth)\b',
            re.IGNORECASE
        )
        for art in articles:
            title = (art.get('title') or '').lower()
            pub = art.get('publisher', 'News Source')
            if _neg_pattern.search(title):
                art['_support'] = 'contradict'
                art['relevance'] = f"Contradicts claim — {pub} reporting flags inaccuracies or debunking analysis."
            else:
                art['_support'] = 'support'
                art['relevance'] = f"Supports claim context — {pub} coverage reports on these events."
            art['retrieved_status'] = 'Retrieved & Reviewed'
        return articles

    # ── Evidence evaluation → verdict ─────────────────────────────────────────

    def _evaluate_evidence(
        self,
        fact_checks: list[dict],
        news_articles: list[dict],
        entities: dict,
        text: str
    ) -> tuple[str, int, str, list[str]]:
        """
        Determines the verdict using 4 standard categories:
          VERIFIED  — reliable evidence supports the claim
          FALSE     — reliable evidence contradicts the claim
          MISLEADING — partial truth with missing context
          UNVERIFIED — insufficient evidence to decide

        Returns: (verdict, trust_score, explanation, why_bullets)
        """
        why = []
        num_fc = len(fact_checks)
        num_news = len(news_articles)
        num_auth = sum(1 for a in news_articles if a.get('is_authoritative'))
        high_rel_count = sum(1 for a in news_articles if a.get('_relevance', 0.0) >= 0.50)

        # ── 1. Fact-Check Database Evaluation ─────────────────────────────────
        fc_false_count = 0
        fc_true_count  = 0
        fc_misleading_count = 0

        for fc in fact_checks:
            v_str = (fc.get('verdict') or '').lower()
            if any(r in v_str for r in ['misleading', 'altered', 'context', 'exaggerated']):
                fc_misleading_count += 1
            elif any(r in v_str for r in _FALSE_RATINGS):
                fc_false_count += 1
            elif any(r in v_str for r in _TRUE_RATINGS):
                fc_true_count += 1

        if fc_false_count > 0 and fc_false_count >= fc_true_count:
            trust_score = min(95, 65 + fc_false_count * 15)
            why.append(f"Independent fact-checkers rated this claim as FALSE ({fc_false_count} check(s)).")
            return (
                "FALSE",
                trust_score,
                "FALSE — The claim is contradicted by credible fact-checking evidence.",
                why
            )

        if fc_misleading_count > 0:
            trust_score = 60
            why.append(f"Fact-checkers flagged this item for misleading wording or missing context ({fc_misleading_count} check(s)).")
            return (
                "MISLEADING",
                trust_score,
                "MISLEADING — Some claims contain truth but important context is missing or incorrectly presented.",
                why
            )

        if fc_true_count > 0:
            trust_score = min(95, 70 + fc_true_count * 12)
            why.append(f"Independent fact-checkers confirmed this claim as TRUE ({fc_true_count} check(s)).")
            return (
                "VERIFIED",
                trust_score,
                "VERIFIED — Reliable fact-checking organizations corroborate the central claims.",
                why
            )

        # ── 2. Live News Articles Evaluation ──────────────────────────────────
        contradicting_news = [a for a in news_articles if a.get('_support') == 'contradict']
        if len(contradicting_news) >= 2:
            trust_score = 75
            why.append(f"Retrieved {len(contradicting_news)} live news reports contradicting this claim.")
            return (
                "FALSE",
                trust_score,
                "FALSE — Multiple credible sources directly contradict the claim.",
                why
            )

        if num_news >= 2 and num_auth >= 1 and high_rel_count >= 1:
            trust_score = min(95, 50 + (num_news * 7) + (num_auth * 12) + (high_rel_count * 10))
            why.append(f"Retrieved {num_news} matching live news article(s) covering this claim.")
            why.append(f"Includes reporting from {num_auth} established authoritative publisher(s).")
            return (
                "VERIFIED",
                trust_score,
                "VERIFIED — Reliable sources corroborate the central claims.",
                why
            )

        if num_news >= 2:
            trust_score = min(74, 45 + (num_news * 8))
            why.append(f"Retrieved {num_news} matching news articles on this topic.")
            why.append("Some claims are corroborated, while other details remain unconfirmed.")
            return (
                "MISLEADING",
                trust_score,
                "MISLEADING — Some claims are corroborated, while others remain uncertain or lack full context.",
                why
            )

        if num_news == 1:
            trust_score = 35
            why.append("Only 1 matching news article found — limited volume for full corroboration.")
            return (
                "UNVERIFIED",
                trust_score,
                "UNVERIFIED — There is insufficient reliable evidence to confirm or reject the claims.",
                why
            )

        # No sources found
        trust_score = 10
        why.append("No matching live news articles or fact-check database entries were found.")
        why.append("The claim may be too recent, localized, or unannounced.")
        return (
            "UNVERIFIED",
            trust_score,
            "UNVERIFIED — We could not find sufficient reliable evidence to confirm or disprove this claim.",
            why
        )

    # ── Empty input response ──────────────────────────────────────────────────

    def _build_empty_response(self, text: str, url: str, err: str, timestamp: str = '') -> dict:
        explain = err if err else "Please provide a valid news headline, article, or statement (at least 5 characters)."
        return {
            'is_news_relevant': True,
            'non_news_reason': '',
            'analysis_timestamp': timestamp,
            'input_url': url,
            'url_fetch_error': err,
            'text_analyzed': text,
            'verdict': 'UNVERIFIED',
            'confidence_level': 'Low',
            'confidence_explanation': '',
            'trust_score': 0,
            'summary': explain,
            'explanation': explain,
            'why_result': [explain],
            'final_conclusion': explain,
            'claims': [],
            'claim_analysis': [],
            'entities': {},
            'queries': [],
            'verifiable_facts': [],
            'opinions_speculation': [],
            'misleading_indicators': [err] if err else [],
            'uncertainty_explanation': "Input text was empty or invalid.",
            'sources': [],
            'fact_checks': [],
            'news_articles': [],
            'supporting_evidence': [],
            'contradicting_evidence': [],
        }

    # ── Non-news input response ───────────────────────────────────────────────

    def _build_non_news_response(self, text: str, reason: str, timestamp: str = '') -> dict:
        default_reason = (
            "The submitted content does not appear to be a news headline, article, "
            "or factual claim. This tool analyzes news stories, headlines, factual statements, "
            "and article URLs. Try pasting a news headline or claim you want to verify."
        )
        return {
            'is_news_relevant': False,
            'non_news_reason': reason or default_reason,
            'analysis_timestamp': timestamp,
            'input_url': '',
            'url_fetch_error': '',
            'text_analyzed': text[:500],
            'verdict': 'NOT_APPLICABLE',
            'confidence_level': 'N/A',
            'confidence_explanation': '',
            'trust_score': 0,
            'summary': '',
            'explanation': '',
            'why_result': [],
            'final_conclusion': '',
            'claims': [],
            'claim_analysis': [],
            'entities': {},
            'queries': [],
            'verifiable_facts': [],
            'opinions_speculation': [],
            'misleading_indicators': [],
            'uncertainty_explanation': '',
            'sources': [],
            'fact_checks': [],
            'news_articles': [],
            'supporting_evidence': [],
            'contradicting_evidence': [],
        }
