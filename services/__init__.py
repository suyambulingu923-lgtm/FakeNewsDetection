# services package
# ─────────────────────────────────────────────────────────────────
# Exports the three core service classes for easy importing.
#
# Usage:
#   from services import VerificationEngine, NewsAPI, FactCheckAPI
# ─────────────────────────────────────────────────────────────────

from services.verification_engine import VerificationEngine
from services.news_api             import NewsAPI
from services.fact_check_api       import FactCheckAPI
from services.claim_extractor      import ClaimExtractor

__all__ = ['VerificationEngine', 'NewsAPI', 'FactCheckAPI', 'ClaimExtractor']
