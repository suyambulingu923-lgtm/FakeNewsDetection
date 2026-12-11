// ==========================================================================
// News Analyzer — Client JavaScript
// Airbnb-Inspired AJAX-based analysis, loading animations, & result rendering
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
    const newsInput      = document.getElementById('newsInput');
    const charCount      = document.getElementById('charCount');
    const searchBtn      = document.getElementById('searchBtn');
    const errorBox       = document.getElementById('errorBox');
    const inputSection   = document.getElementById('inputSection');
    const loadingSection = document.getElementById('loadingSection');
    const resultSection  = document.getElementById('resultSection');

    let isAnalyzing = false;

    // ── Character counter ────────────────────────────────────────────────────
    function updateCounter() {
        if (!newsInput || !charCount) return;
        charCount.textContent = newsInput.value.length.toLocaleString();
    }

    if (newsInput) {
        newsInput.addEventListener('input', updateCounter);
        updateCounter();
    }

    // ── Sample Claim Pills ───────────────────────────────────────────────────
    document.querySelectorAll('.sample-pill').forEach(pill => {
        pill.addEventListener('click', () => {
            const text = pill.getAttribute('data-text');
            if (newsInput && text) {
                newsInput.value = text;
                updateCounter();
                newsInput.focus();
            }
        });
    });

    // ── Show / hide sections ─────────────────────────────────────────────────
    function showSection(section) {
        [inputSection, loadingSection, resultSection].forEach(s => {
            if (s) s.style.display = 'none';
        });
        if (section) section.style.display = '';
    }

    function showError(msg) {
        if (!errorBox) return;
        errorBox.textContent = msg;
        errorBox.style.display = '';
    }

    function hideError() {
        if (errorBox) errorBox.style.display = 'none';
    }



    // ── Search News button ───────────────────────────────────────────────────
    if (searchBtn) {
        searchBtn.addEventListener('click', handleAnalyze);
    }

    // Keyboard shortcut (Ctrl+Enter or Cmd+Enter)
    if (newsInput) {
        newsInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                handleAnalyze();
            }
        });
    }

    async function handleAnalyze() {
        if (isAnalyzing) return;

        const text = newsInput ? newsInput.value.trim() : '';
        hideError();

        if (!text) {
            showError('Please paste or type a news headline, article, or claim to analyze.');
            if (newsInput) newsInput.focus();
            return;
        }

        if (text.length < 5) {
            showError('Input is too short. Please enter a complete news headline or claim.');
            if (newsInput) newsInput.focus();
            return;
        }

        // Start analysis
        isAnalyzing = true;
        if (searchBtn) searchBtn.disabled = true;

        showSection(loadingSection);

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text }),
            });

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.error || `Server error (${response.status})`);
            }

            const data = await response.json();

            if (!data.success) {
                throw new Error(data.error || 'Analysis failed.');
            }

            renderResult(data);

        } catch (err) {
            showSection(inputSection);
            showError(err.message || 'Analysis failed. Please check your connection and try again.');
        } finally {
            isAnalyzing = false;
            if (searchBtn) searchBtn.disabled = false;
        }
    }

    // ── Render result ────────────────────────────────────────────────────────
    function renderResult(data) {
        if (!resultSection) return;

        // Non-news content
        if (data.is_news_relevant === false) {
            resultSection.innerHTML = renderNonNews(data);
            showSection(resultSection);
            attachNewAnalysisHandler();
            return;
        }

        const verdict = data.verdict || 'UNVERIFIED';
        const confidence = data.confidence || 'Low';
        const summary = data.summary || data.explanation || '';
        const whatWeFound = data.what_we_found || [];
        const claimsChecked = data.claims_checked || [];
        const ml = data.ml || {};
        const sources = data.sources || [];
        const timestamp = data.analysis_timestamp || '';

        let html = '';

        // ── Verdict Banner ───────────────────────────────────────────────
        html += `
        <div class="verdict-banner verdict-${esc(verdict)}">
            <div class="verdict-label">Analysis Verdict</div>
            <div class="verdict-value">${verdictDisplay(verdict)}</div>
            <div class="verdict-confidence">Confidence: ${esc(confidence)}</div>
        </div>`;

        // ── Summary ──────────────────────────────────────────────────────
        if (summary) {
            html += `
            <div class="result-card">
                <div class="result-card-title">Executive Summary</div>
                <p>${esc(summary)}</p>
            </div>`;
        }

        // ── What we found ────────────────────────────────────────────────
        if (whatWeFound.length > 0) {
            html += `
            <div class="result-card">
                <div class="result-card-title">What We Found</div>
                <ul>${whatWeFound.map(w => `<li>${esc(w)}</li>`).join('')}</ul>
            </div>`;
        }

        // ── ML Analysis ─────────────────────────────────────────────────
        const mlConfidence = parseFloat(ml.confidence) || 0;
        html += `
        <div class="result-card">
            <div class="result-card-title">Machine Learning Classification</div>
            <div class="ml-result">
                <span class="ml-badge ml-${esc(ml.prediction || 'UNKNOWN')}">
                    Classifier Prediction: ${esc(ml.prediction || 'N/A')}
                </span>
                <span class="ml-confidence">${mlConfidence}% confidence</span>
            </div>
            <div class="ml-bar-container">
                <div class="ml-bar-fill" style="width: ${mlConfidence}%;"></div>
            </div>
            <p class="ml-disclaimer">${esc(ml.explanation || 'ML confidence represents statistical linguistic patterns from training data. It is complemented by live fact-checking.')}</p>
        </div>`;

        // ── Claims Checked ───────────────────────────────────────────────
        if (claimsChecked.length > 0) {
            let claimsHtml = claimsChecked.map(c => {
                const st = normalizeStatus(c.status);
                return `
                <div class="claim-item">
                    <div class="claim-header">
                        <span class="claim-status-dot ${st}"></span>
                        <span class="claim-status-label ${st}">${esc(st)}</span>
                    </div>
                    <div class="claim-text">${esc(c.claim)}</div>
                    <div class="claim-reason">${esc(c.reason)}</div>
                </div>`;
            }).join('');

            html += `
            <div class="result-card">
                <div class="result-card-title">Claims Checked</div>
                ${claimsHtml}
            </div>`;
        }

        // ── Sources ──────────────────────────────────────────────────────
        if (sources.length > 0) {
            let sourcesHtml = sources.map(s => {
                const hasUrl = s.url && s.url !== '#' && s.url.startsWith('http');
                return `
                <div class="source-card">
                    <div class="source-info">
                        <div class="source-name">${esc(s.name || 'Source')}</div>
                        <div class="source-title">${esc(s.title || '')}</div>
                        ${s.description ? `<div class="source-desc">${esc(s.description)}</div>` : ''}
                        ${s.date ? `<div class="source-date">${esc(s.date)}</div>` : ''}
                        ${s.source_type ? `<span class="source-type-badge">${esc(s.source_type)}</span>` : ''}
                    </div>
                    ${hasUrl ? `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer" class="btn-view-source">View Source ↗</a>` : ''}
                </div>`;
            }).join('');

            html += `
            <div class="result-card">
                <div class="result-card-title">Retrieved Evidence Sources (${sources.length})</div>
                ${sourcesHtml}
            </div>`;
        } else {
            html += `
            <div class="result-card">
                <div class="result-card-title">Sources</div>
                <p style="color:var(--text-secondary);">No matching sources were retrieved for this claim. The verdict is based on available evidence.</p>
            </div>`;
        }

        // ── Timestamp ────────────────────────────────────────────────────
        if (timestamp) {
            html += `<p style="text-align:center;font-size:12px;color:var(--text-muted);margin-top:8px;">Verification completed: ${esc(timestamp)}</p>`;
        }

        // ── New Analysis Button ──────────────────────────────────────────
        html += `
        <button class="btn-new-analysis" id="newAnalysisBtn">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="1 4 1 10 7 10"></polyline>
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"></path>
            </svg>
            Verify Another News Claim
        </button>`;

        resultSection.innerHTML = html;
        showSection(resultSection);
        attachNewAnalysisHandler();

        // Scroll to top of result
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    // ── Render non-news result ───────────────────────────────────────────────
    function renderNonNews(data) {
        const reason = data.non_news_reason ||
            'The submitted content does not appear to be a news headline, article, or factual claim.';

        return `
        <div class="non-news-card">
            <div class="non-news-icon">ℹ️</div>
            <div class="non-news-title">Not a News Claim</div>
            <div class="non-news-reason">${esc(reason)}</div>
            <p style="font-size:14px;color:var(--text-secondary);max-width:480px;margin:0 auto 28px;line-height:1.6;">
                This tool analyzes news headlines, articles, factual claims, and statements.
                Try pasting a news headline or claim you want to verify.
            </p>
        </div>
        <button class="btn-new-analysis" id="newAnalysisBtn">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="1 4 1 10 7 10"></polyline>
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"></path>
            </svg>
            Try Again
        </button>`;
    }

    // ── New Analysis handler ─────────────────────────────────────────────────
    function attachNewAnalysisHandler() {
        const btn = document.getElementById('newAnalysisBtn');
        if (btn) {
            btn.addEventListener('click', () => {
                if (newsInput) newsInput.value = '';
                updateCounter();
                hideError();
                showSection(inputSection);
                if (newsInput) newsInput.focus();
                window.scrollTo({ top: 0, behavior: 'smooth' });
            });
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────────────
    function esc(str) {
        if (str === null || str === undefined) return '';
        const div = document.createElement('div');
        div.textContent = String(str);
        return div.innerHTML;
    }

    function verdictDisplay(v) {
        const map = {
            'VERIFIED': '✓ VERIFIED',
            'FALSE': '⚠ FALSE',
            'MISLEADING': '⚠ MISLEADING',
            'UNVERIFIED': '? UNVERIFIED',
        };
        return map[v] || v;
    }

    function normalizeStatus(status) {
        if (!status) return 'UNVERIFIED';
        const s = status.toUpperCase().trim();
        if (s.includes('VERIFIED') || s.includes('TRUE') || s.includes('SUPPORTED') || s === 'VERIFIED') return 'VERIFIED';
        if (s.includes('FALSE') || s.includes('FAKE') || s.includes('CONTRADICTED')) return 'FALSE';
        if (s.includes('MISLEADING') || s.includes('PARTIAL')) return 'MISLEADING';
        return 'UNVERIFIED';
    }
});
