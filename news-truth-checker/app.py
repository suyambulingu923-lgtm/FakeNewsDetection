"""
app.py — News Truth Checker Flask Application
=============================================
Evidence-based news verification.

Pipeline:
  1. Receive user claim
  2. Run multi-query internet search (DuckDuckGo)
  3. Collect evidence from real web sources
  4. Send evidence to Gemini (primary AI) for analysis
  5. If Gemini fails → fallback to Groq
  6. Return structured verdict with confidence + sources

API Priority: Gemini (primary) → Groq (secondary/fallback)

Verdict levels:
  VERIFIED_TRUE | LIKELY_TRUE | UNVERIFIED | LIKELY_FALSE | FALSE | SATIRE_MISLEADING

Run:  python app.py
"""

import os
import webbrowser
from threading import Timer
from flask import Flask, render_template, request, jsonify
from config import Config
from services.internet_search import search_claim
from services.verdict_engine import analyze_evidence, VERDICT_UNVERIFIED

app = Flask(__name__)
app.config.from_object(Config)

MAX_TEXT_LENGTH = 8000
MIN_TEXT_LENGTH = 10


# ─────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    POST /api/analyze
    Body: { "text": "news claim text" }

    Full evidence-based pipeline:
      Step 1 — Internet search (DuckDuckGo, multiple queries)
      Step 2 — Evidence collection from fetched pages
      Step 3 — AI analysis of evidence (Gemini → Groq fallback)
      Step 4 — Structured verdict returned

    Response:
    {
      "success": true,
      "verdict": "VERIFIED_TRUE|LIKELY_TRUE|UNVERIFIED|LIKELY_FALSE|FALSE|SATIRE_MISLEADING",
      "confidence": 82,
      "claim_summary": "...",
      "verdict_explanation": "...",
      "evidence_summary": "...",
      "supporting_points": [...],
      "contradicting_points": [...],
      "sources": [...],
      "is_breaking_news": false,
      "date_assessment": "...",
      "important_caveats": "...",
      "search_result_count": 7,
      "message": "..."
    }
    """
    try:
        # ── Input validation ────────────────────────────────────────
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"success": False, "error": "Invalid request body."}), 400

        text = data.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"success": False, "error": "Please paste some news to analyze."}), 400

        text = text.strip()

        if len(text) < MIN_TEXT_LENGTH:
            return jsonify({"success": False, "error": "Please enter a longer news claim."}), 400

        if len(text) > MAX_TEXT_LENGTH:
            return jsonify({
                "success": False,
                "error": f"Text is too long. Please keep it under {MAX_TEXT_LENGTH} characters.",
            }), 400

        # ── STEP 1 & 2: Internet Search + Evidence Collection ───────
        try:
            search_data = search_claim(text, fetch_content=True)
        except Exception as exc:
            app.logger.warning(f"Internet search failed: {exc}")
            # Search failure → return UNVERIFIED (not fake)
            return jsonify({
                "success":              True,
                "verdict":              VERDICT_UNVERIFIED,
                "confidence":           0,
                "claim_summary":        text[:200],
                "verdict_explanation":  "Unable to search the internet for this claim.",
                "evidence_summary":     "Internet search failed. No evidence was collected.",
                "supporting_points":    [],
                "contradicting_points": [],
                "sources":              [],
                "is_breaking_news":     False,
                "date_assessment":      "",
                "important_caveats": (
                    "The internet search could not be completed. "
                    "No classification of true/false was made. "
                    "Please try again later."
                ),
                "search_result_count":  0,
                "message": (
                    "Unable to verify — internet search failed. "
                    "This does NOT mean the claim is false."
                ),
            })

        # ── STEP 3: AI Analysis of Evidence ─────────────────────────
        try:
            verdict_data = analyze_evidence(text, search_data)
        except PermissionError:
            return jsonify({
                "success": False,
                "error":   "AI API key is invalid or not configured in .env",
            }), 500
        except RuntimeError as exc:
            app.logger.error(f"AI analysis failed: {exc}")
            return jsonify({
                "success": False,
                "error":   "AI analysis failed. Please try again.",
            }), 503
        except Exception as exc:
            app.logger.error(f"Unexpected AI error: {exc}")
            return jsonify({
                "success": False,
                "error":   "Unable to complete verification right now.",
            }), 503

        # ── STEP 4: Build Response ───────────────────────────────────
        verdict     = verdict_data.get("verdict", VERDICT_UNVERIFIED)
        confidence  = verdict_data.get("confidence", 0)

        # Build sources list — only include validated sources
        sources = []
        for s in verdict_data.get("sources_checked", []):
            sources.append({
                "name":          s.get("name", ""),
                "url":           s.get("url"),      # already validated/nulled
                "headline":      s.get("headline", ""),
                "date":          s.get("date", ""),
                "trust_level":   s.get("trust_level", "MEDIUM"),
                "relevance":     s.get("relevance", ""),
                "supports_claim": s.get("supports_claim", True),
            })

        return jsonify({
            "success":              True,
            "verdict":              verdict,
            "confidence":           confidence,
            "claim_summary":        verdict_data.get("claim_summary", ""),
            "verdict_explanation":  verdict_data.get("verdict_explanation", ""),
            "evidence_summary":     verdict_data.get("evidence_summary", ""),
            "supporting_points":    verdict_data.get("supporting_points", []),
            "contradicting_points": verdict_data.get("contradicting_points", []),
            "sources":              sources,
            "is_breaking_news":     verdict_data.get("is_breaking_news", False),
            "date_assessment":      verdict_data.get("date_assessment", ""),
            "important_caveats":    verdict_data.get("important_caveats", ""),
            "primary_source_found": verdict_data.get("primary_source_found", False),
            "ai_note":              verdict_data.get("ai_interpretation_note", ""),
            "search_result_count":  verdict_data.get("_search_result_count", 0),
            "message":              _verdict_message(verdict, confidence),
        })

    except Exception as exc:
        app.logger.error(f"Unhandled error in /api/analyze: {exc}")
        return jsonify({
            "success": False,
            "error":   "An unexpected error occurred. Please try again.",
        }), 500


def _verdict_message(verdict: str, confidence: int) -> str:
    """Generate a human-readable top-line message for the verdict."""
    messages = {
        "VERIFIED_TRUE":     f"Strong evidence supports this claim. ({confidence}% confidence)",
        "LIKELY_TRUE":       f"Available evidence suggests this claim is likely true. ({confidence}% confidence)",
        "UNVERIFIED":        "Insufficient reliable evidence found online. This does NOT mean the claim is false.",
        "LIKELY_FALSE":      f"Available evidence suggests this claim may be inaccurate. ({confidence}% confidence)",
        "FALSE":             f"Credible evidence directly contradicts this claim. ({confidence}% confidence)",
        "SATIRE_MISLEADING": "This content appears to be satirical, misleading, or presented out of context.",
    }
    return messages.get(verdict, "Verification result available.")


# ─────────────────────────────────────────────────────────────────
#  ERROR HANDLERS
# ─────────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Not found."}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


# ─────────────────────────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────────────────────────

def _open_browser():
    try:
        webbrowser.open_new("http://127.0.0.1:5000")
    except Exception:
        pass


if __name__ == "__main__":
    gemini_ok = "OK" if Config.GEMINI_API_KEY else "MISSING"
    groq_ok   = "OK" if Config.GROQ_API_KEY   else "MISSING"

    print("=" * 60)
    print("  NEWS TRUTH CHECKER  —  Evidence-Based Verification")
    print("  API: Gemini (primary) --> Groq (fallback)")
    print("-" * 60)
    print(f"  Gemini  : {gemini_ok} — {Config.GEMINI_MODEL}")
    print(f"  Groq    : {groq_ok}   — {Config.GROQ_MODEL}")
    print(f"  Search  : DuckDuckGo (no API key)")
    print("-" * 60)
    print("  Verdicts: VERIFIED_TRUE | LIKELY_TRUE | UNVERIFIED")
    print("            LIKELY_FALSE | FALSE | SATIRE_MISLEADING")
    print("-" * 60)
    print("  URL     : http://127.0.0.1:5000")
    print("=" * 60)

    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        Timer(1.2, _open_browser).start()

    app.run(host="127.0.0.1", port=5000, debug=True)
