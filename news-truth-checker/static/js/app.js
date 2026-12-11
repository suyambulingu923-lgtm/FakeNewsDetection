/**
 * News Truth Checker — Evidence-Based Verification Frontend
 *
 * Handles:
 * - Form submission to /api/analyze
 * - Animated step progress while searching
 * - Rendering all 6 verdict types with evidence, sources, confidence ring
 * - No mock data — all content comes from the API response
 */

document.addEventListener('DOMContentLoaded', () => {

    /* ── DOM ── */
    const form         = document.getElementById('news-form');
    const textarea     = document.getElementById('news-text');
    const analyzeBtn   = document.getElementById('analyze-btn');
    const loadingArea  = document.getElementById('loading-area');
    const loadingHdl   = document.getElementById('loading-headline');
    const resultArea   = document.getElementById('result-area');

    // Verdict banner
    const verdictBanner  = document.getElementById('verdict-banner');
    const verdictIcon    = document.getElementById('verdict-icon');
    const verdictLabel   = document.getElementById('verdict-label');
    const verdictSub     = document.getElementById('verdict-sub');
    const verdictMsg     = document.getElementById('verdict-message');
    const breakingBadge  = document.getElementById('breaking-badge');

    // Confidence ring
    const ringFill       = document.getElementById('ring-fill');
    const confValue      = document.getElementById('confidence-value');

    // Evidence
    const evidenceSummary   = document.getElementById('evidence-summary');
    const supportSection    = document.getElementById('supporting-section');
    const supportList       = document.getElementById('supporting-list');
    const contradictSection = document.getElementById('contradicting-section');
    const contradictList    = document.getElementById('contradicting-list');

    // Sources
    const sourcesSection = document.getElementById('sources-section');
    const sourcesList    = document.getElementById('sources-list');
    const sourceCountBdg = document.getElementById('source-count-badge');

    // Date
    const dateSection    = document.getElementById('date-section');
    const dateAssessment = document.getElementById('date-assessment');

    // Caveat
    const caveatSection  = document.getElementById('caveat-section');
    const caveatText     = document.getElementById('caveat-text');

    // Stats
    const statResults    = document.getElementById('stat-results');
    const statPrimary    = document.getElementById('stat-primary');

    // Try again
    const tryAgainBtn    = document.getElementById('try-again-btn');

    // Steps
    const steps = [
        document.getElementById('step-1'),
        document.getElementById('step-2'),
        document.getElementById('step-3'),
        document.getElementById('step-4'),
    ];

    /* ── Verdict Config ── */
    const VERDICT_CONFIG = {
        VERIFIED_TRUE: {
            icon: '✓', label: 'VERIFIED TRUE',
            sub:  'STRONG EVIDENCE SUPPORTS THIS CLAIM',
            cls:  'verdict-true',
        },
        LIKELY_TRUE: {
            icon: '✓', label: 'LIKELY TRUE',
            sub:  'AVAILABLE EVIDENCE LEANS TRUE',
            cls:  'verdict-likely',
        },
        UNVERIFIED: {
            icon: '?', label: 'UNVERIFIED / INCONCLUSIVE',
            sub:  'INSUFFICIENT EVIDENCE TO DETERMINE',
            cls:  'verdict-unverif',
        },
        LIKELY_FALSE: {
            icon: '⚠', label: 'LIKELY FALSE',
            sub:  'EVIDENCE SUGGESTS CLAIM MAY BE INACCURATE',
            cls:  'verdict-lfalse',
        },
        FALSE: {
            icon: '✗', label: 'FALSE',
            sub:  'CREDIBLE EVIDENCE CONTRADICTS THIS CLAIM',
            cls:  'verdict-false',
        },
        SATIRE_MISLEADING: {
            icon: '⚠', label: 'SATIRE / MISLEADING',
            sub:  'CONTENT IS DISTORTED OR OUT OF CONTEXT',
            cls:  'verdict-satire',
        },
    };

    /* ── Helpers ── */
    function esc(str) {
        if (str == null) return '';
        return String(str)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;')
            .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    function setStep(idx, state) {
        const el = steps[idx];
        if (!el) return;
        el.className = `step ${state}`;
        const icons = { active: '●', done: '✓', pending: '○' };
        el.querySelector('.step-icon').textContent = icons[state] || '○';
    }

    function resetSteps() {
        steps.forEach((_, i) => setStep(i, 'pending'));
    }

    function allStepsDone() {
        steps.forEach((_, i) => setStep(i, 'done'));
    }

    /* ── Animated Step Progress ── */
    let stepTimer = null;

    function startStepAnimation() {
        if (!steps[0]) return;
        resetSteps();
        setStep(0, 'active');
        loadingHdl.textContent = 'Searching internet sources...';
        let cur = 0;
        const delays = [4000, 7000, 10000];
        const labels = [
            'Fetching page content...',
            'Analyzing evidence with AI...',
            'Generating verdict...',
        ];
        function advance() {
            setStep(cur, 'done');
            cur++;
            if (cur < steps.length) {
                setStep(cur, 'active');
                loadingHdl.textContent = labels[cur - 1] || 'Processing...';
                if (cur < delays.length) {
                    stepTimer = setTimeout(advance, delays[cur]);
                }
            }
        }
        stepTimer = setTimeout(advance, delays[0]);
    }

    function stopAnimation() {
        if (stepTimer) { clearTimeout(stepTimer); stepTimer = null; }
    }

    /* ── Confidence Ring ── */
    function setConfidenceRing(pct, verdictClass) {
        const circumference = 113.1; // 2π × 18
        const offset = circumference - (pct / 100) * circumference;

        // Map verdict class → stroke color
        const colors = {
            'verdict-true':    '#10b981',
            'verdict-likely':  '#34d399',
            'verdict-unverif': '#f59e0b',
            'verdict-lfalse':  '#f97316',
            'verdict-false':   '#ef4444',
            'verdict-satire':  '#a855f7',
        };
        ringFill.style.stroke = colors[verdictClass] || '#3b82f6';
        ringFill.style.strokeDashoffset = offset;
        confValue.textContent = pct + '%';
    }

    /* ── Render Result ── */
    function renderResult(data) {
        resultArea.classList.remove('hidden');

        const verdict = data.verdict || 'UNVERIFIED';
        const cfg     = VERDICT_CONFIG[verdict] || VERDICT_CONFIG.UNVERIFIED;
        const confidence = typeof data.confidence === 'number' ? data.confidence : 0;

        // Verdict banner
        const allVerdictClasses = Object.values(VERDICT_CONFIG).map(c => c.cls);
        verdictBanner.classList.remove(...allVerdictClasses);
        verdictBanner.classList.add(cfg.cls);

        verdictIcon.textContent  = cfg.icon;
        verdictLabel.textContent = cfg.label;
        verdictSub.textContent   = cfg.sub;
        verdictMsg.textContent   = data.message || '';

        // Confidence ring (animate after DOM paint)
        setConfidenceRing(0, cfg.cls);
        setTimeout(() => setConfidenceRing(confidence, cfg.cls), 80);

        // Breaking news
        if (data.is_breaking_news) {
            breakingBadge.classList.remove('hidden');
        } else {
            breakingBadge.classList.add('hidden');
        }

        // Evidence summary
        evidenceSummary.textContent = data.evidence_summary || 'No evidence summary available.';

        // Supporting points
        const supporting = data.supporting_points || [];
        if (supporting.length) {
            supportList.innerHTML = supporting
                .map(p => `<li>${esc(p)}</li>`)
                .join('');
            supportSection.classList.remove('hidden');
        } else {
            supportSection.classList.add('hidden');
        }

        // Contradicting points
        const contradicting = data.contradicting_points || [];
        if (contradicting.length) {
            contradictList.innerHTML = contradicting
                .map(p => `<li>${esc(p)}</li>`)
                .join('');
            contradictSection.classList.remove('hidden');
        } else {
            contradictSection.classList.add('hidden');
        }

        // Sources
        const sources = data.sources || [];
        sourceCountBdg.textContent = sources.length;

        if (sources.length) {
            sourcesList.innerHTML = sources.map(s => {
                const trustCls = `trust-${s.trust_level || 'MEDIUM'}`;
                const supportsText = s.supports_claim === false
                    ? '<span class="source-supports supports-no">✗ CONTRADICTS</span>'
                    : s.supports_claim === true
                    ? '<span class="source-supports supports-yes">✓ SUPPORTS</span>'
                    : '';

                const urlHtml = s.url
                    ? `<a class="source-link" href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">View source ↗</a>`
                    : '';

                return `
                <div class="source-card">
                    <span class="source-trust ${trustCls}">${esc(s.trust_level || 'MED')}</span>
                    <div class="source-body">
                        <div class="source-name">${esc(s.name || s.url || 'Unknown source')}</div>
                        ${s.headline ? `<div class="source-headline">${esc(s.headline)}</div>` : ''}
                        <div class="source-meta">
                            ${s.date ? `<span class="source-date">📅 ${esc(s.date)}</span>` : ''}
                            ${supportsText}
                            ${urlHtml}
                        </div>
                    </div>
                </div>`;
            }).join('');
            sourcesSection.classList.remove('hidden');
        } else {
            sourcesList.innerHTML = '<div class="meta-text">No sources could be retrieved from internet search.</div>';
        }

        // Date assessment
        if (data.date_assessment) {
            dateAssessment.textContent = data.date_assessment;
            dateSection.classList.remove('hidden');
        } else {
            dateSection.classList.add('hidden');
        }

        // Caveats
        if (data.important_caveats) {
            caveatText.textContent = '⚠ ' + data.important_caveats;
            caveatSection.classList.remove('hidden');
        } else {
            caveatSection.classList.add('hidden');
        }

        // Search stats
        const rc = data.search_result_count;
        if (typeof rc === 'number') {
            statResults.textContent = `${rc} search results collected`;
            statResults.classList.remove('hidden');
        }
        if (data.primary_source_found) {
            statPrimary.textContent = '✓ Primary source found';
            statPrimary.classList.remove('hidden');
        } else {
            statPrimary.classList.add('hidden');
        }
    }

    /* ── Render Error ── */
    function renderError(message) {
        resultArea.classList.remove('hidden');
        // Show error in a banner inside result area
        const existingErr = document.getElementById('error-banner');
        if (existingErr) existingErr.remove();

        const banner = document.createElement('div');
        banner.id = 'error-banner';
        banner.className = 'error-banner';
        banner.textContent = '⚠ ' + (message || 'Verification failed. Please try again.');
        resultArea.prepend(banner);

        verdictBanner.classList.add('hidden');
    }

    /* ── Reset UI ── */
    function resetUI() {
        resultArea.classList.add('hidden');
        verdictBanner.classList.remove('hidden');
        sourcesList.innerHTML = '';
        supportList.innerHTML = '';
        contradictList.innerHTML = '';
        const eb = document.getElementById('error-banner');
        if (eb) eb.remove();
        setConfidenceRing(0, 'verdict-unverif');
    }

    /* ── Try Again ── */
    tryAgainBtn.addEventListener('click', () => {
        resetUI();
        textarea.value = '';
        textarea.focus();
    });

    /* ── Form Submit ── */
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = textarea.value.trim();
        if (!text) {
            alert('Please paste some news to analyze.');
            textarea.focus();
            return;
        }

        resetUI();
        analyzeBtn.disabled = true;
        loadingArea.classList.remove('hidden');
        startStepAnimation();

        try {
            const response = await fetch('/api/analyze', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify({ text }),
            });

            const data = await response.json();

            stopAnimation();
            allStepsDone();
            await new Promise(r => setTimeout(r, 500));

            loadingArea.classList.add('hidden');
            analyzeBtn.disabled = false;

            if (!data.success) {
                renderError(data.error || 'Verification failed.');
                return;
            }

            renderResult(data);

        } catch (err) {
            stopAnimation();
            allStepsDone();
            loadingArea.classList.add('hidden');
            analyzeBtn.disabled = false;
            console.error('Fetch error:', err);
            renderError('Network error. Please check your connection and try again.');
        }
    });

});
