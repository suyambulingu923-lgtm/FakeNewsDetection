# =============================================
# app.py - News Analyzer Flask Application
# =============================================
# Machine Learning & Factual News Verification System
# =============================================
#
# Run: python app.py
# Open: http://127.0.0.1:8080
#
# Routes:
#   GET  /              → Home page (news input form)
#   POST /api/analyze   → JSON analysis endpoint (AJAX)
#   GET  /api/status    → API connectivity status (JSON)
# =============================================

import os
from dotenv import load_dotenv

load_dotenv()

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
)
from predict import FakeNewsDetector
from services.verification_engine import VerificationEngine

# =============================================
# FLASK APP INITIALIZATION
# =============================================
app = Flask(
    __name__,
    template_folder='templates',
    static_folder='static'
)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Load engines once at startup
detector = FakeNewsDetector()
verifier = VerificationEngine()


# Cache-busting headers for development
@app.after_request
def add_no_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


# =============================================
# ROUTES
# =============================================

@app.route('/')
def home():
    """Home Page — the single-page news verification interface."""
    return render_template('home.html', model_loaded=detector.is_loaded)


# =============================================
# MAIN ANALYSIS API — POST /api/analyze
# =============================================

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """
    Core analysis endpoint. Receives news text via JSON, runs the
    full ML + AI + live search pipeline, and returns structured results.

    POST /api/analyze
    Content-Type: application/json
    Body: {"text": "news headline, article, claim, or URL"}
    """
    data = request.get_json(silent=True)

    if not data or 'text' not in data:
        return jsonify({'success': False, 'error': 'Missing "text" field in request body.'}), 400

    text = data['text'].strip()
    if not text:
        return jsonify({'success': False, 'error': 'Please enter a news headline, article, or claim to analyze.'}), 400

    if len(text) < 5:
        return jsonify({'success': False, 'error': 'Input is too short. Please enter a complete news headline or claim.'}), 400

    try:
        # ── 1. Run verification pipeline (AI + search + evidence) ─────────
        verification = verifier.verify(text)

        # ── 2. Check if input is news-relevant ────────────────────────────
        if not verification.get('is_news_relevant', True):
            return jsonify({
                'success': True,
                'is_news_relevant': False,
                'non_news_reason': verification.get('non_news_reason', ''),
            })

        # ── 3. Run ML model prediction ────────────────────────────────────
        text_for_ml = verification.get('text_analyzed') or text
        if detector.is_loaded:
            ml_result = detector.predict(text_for_ml)
        else:
            ml_result = {
                'prediction': 'UNAVAILABLE',
                'confidence': 0.0,
                'explanation': 'ML model not trained yet. Run train_model.py to train.',
                'model_name': 'Not Trained'
            }

        # ── 4. Build clean sources list ───────────────────────────────────
        sources = []
        seen_source_urls = set()
        for s in verification.get('sources', []):
            s_url = (s.get('url') or '#').strip()
            if s_url in seen_source_urls:
                continue
            seen_source_urls.add(s_url)

            sources.append({
                'name': s.get('publisher', 'Unknown Source'),
                'title': s.get('title') or s.get('claim', ''),
                'description': s.get('relevance', s.get('evidence_snippet', '')),
                'date': s.get('published_at') or s.get('review_date', ''),
                'url': s_url,
                'source_type': s.get('source_type', 'News Source'),
                'is_authoritative': s.get('is_authoritative', False),
            })

        # ── 5. Build claims checked list ──────────────────────────────────
        claims_checked = []
        for c in verification.get('claim_analysis', []):
            claims_checked.append({
                'claim': c.get('claim', ''),
                'status': c.get('status', 'UNVERIFIED'),
                'reason': c.get('reason', ''),
            })

        # ── 6. Return structured result ───────────────────────────────────
        return jsonify({
            'success': True,
            'is_news_relevant': True,

            # Verdict
            'verdict': verification.get('verdict', 'UNVERIFIED'),
            'confidence': verification.get('confidence_level', 'Low'),
            'trust_score': verification.get('trust_score', 0),

            # Summary & evidence
            'summary': verification.get('summary', ''),
            'explanation': verification.get('explanation', ''),
            'what_we_found': verification.get('why_result', []),
            'final_conclusion': verification.get('final_conclusion', ''),

            # Claims
            'claims_checked': claims_checked,

            # ML result (separate signal)
            'ml': {
                'prediction': ml_result.get('prediction', 'UNKNOWN'),
                'confidence': round(ml_result.get('confidence', 0.0), 1),
                'explanation': ml_result.get('explanation', ''),
                'model_name': ml_result.get('model_name', 'Unknown'),
            },

            # Sources
            'sources': sources,

            # Timestamp
            'analysis_timestamp': verification.get('analysis_timestamp', ''),
        })

    except Exception as e:
        print(f"[API ANALYZE] Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': 'Analysis failed due to a server error. Please try again.'
        }), 500


# =============================================
# API STATUS — GET /api/status
# =============================================

@app.route('/api/status', methods=['GET'])
def api_status():
    """Returns live connectivity status for configured APIs."""
    statuses = {}

    statuses['google_news_rss'] = {
        'configured': True,
        'label': 'Google News RSS',
        'status': 'Available (Free, No Key Needed)',
    }

    groq_key = os.environ.get('GROQ_API_KEY', '').strip()
    statuses['groq_ai'] = {
        'configured': bool(groq_key and 'YOUR_' not in groq_key),
        'label': 'Groq AI LLM',
        'status': 'Configured' if (groq_key and 'YOUR_' not in groq_key) else 'Not configured (using rule-based fallback)',
    }

    gnews_key = os.environ.get('GNEWS_API_KEY', '').strip()
    statuses['gnews'] = {
        'configured': bool(gnews_key and 'YOUR_' not in gnews_key),
        'label': 'GNews API',
        'status': 'Configured' if (gnews_key and 'YOUR_' not in gnews_key) else 'Not configured (optional)',
    }

    fc_key = os.environ.get('GOOGLE_FACTCHECK_API_KEY', '').strip()
    statuses['factcheck'] = {
        'configured': bool(fc_key and 'YOUR_' not in fc_key),
        'label': 'Google Fact Check API',
        'status': 'Configured' if (fc_key and 'YOUR_' not in fc_key) else 'Not configured (optional)',
    }

    statuses['ml_model'] = {
        'configured': detector.is_loaded,
        'label': 'ML Classification Model',
        'status': 'Loaded' if detector.is_loaded else 'Not trained (run train_model.py)',
    }

    return jsonify(statuses)


# =============================================
# ERROR HANDLERS
# =============================================

@app.errorhandler(404)
def page_not_found(e):
    return render_template('home.html', model_loaded=detector.is_loaded), 404


@app.errorhandler(500)
def internal_error(e):
    return render_template('home.html', model_loaded=detector.is_loaded), 500


# =============================================
# RUN THE APPLICATION
# =============================================
if __name__ == '__main__':
    print("\n" + "=" * 65)
    print("  NEWS ANALYZER — Machine Learning & Factual Verification System")
    print("=" * 65)
    print(f"  ML Model   : {'[OK] Loaded' if detector.is_loaded else '[X] Not Loaded (run train_model.py)'}")
    print(f"  Groq AI    : {'[OK] Configured' if os.environ.get('GROQ_API_KEY','').strip() else '[X] Not set (GROQ_API_KEY)'}")
    print(f"  GNews      : {'[OK] Configured' if os.environ.get('GNEWS_API_KEY','').strip() and 'YOUR_' not in os.environ.get('GNEWS_API_KEY','') else '[-] Optional'}")
    print(f"  Fact Check  : {'[OK] Configured' if os.environ.get('GOOGLE_FACTCHECK_API_KEY','').strip() and 'YOUR_' not in os.environ.get('GOOGLE_FACTCHECK_API_KEY','') else '[-] Optional'}")
    print(f"  URL         : http://127.0.0.1:8080")
    print("=" * 65 + "\n")

    app.run(host='0.0.0.0', port=8080, debug=False)
