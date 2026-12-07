/**
 * DeepFake Detector — Client JS Controller
 * Aligned with DisasterNet & AutoPrice Predictor UI & telemetry conventions.
 */

// 1. THEME, MOTION & SHELL CONTROLS
const CHARTS = {
    sessionSplit: null,
    benchmark: null
};
let lastComparisonData = null;

function getThemeColors() {
    const style = getComputedStyle(document.documentElement);
    return {
        text: style.getPropertyValue('--text').trim() || '#F2EDE4',
        text3: style.getPropertyValue('--text-3').trim() || '#948D82',
        sand: style.getPropertyValue('--sand').trim() || '#C7B69B',
        ok: style.getPropertyValue('--ok').trim() || '#93A08A',
        alert: style.getPropertyValue('--alert').trim() || '#B85C55',
        surface: style.getPropertyValue('--surface').trim() || '#211F1B',
        grid: style.getPropertyValue('--chart-grid').trim() || 'rgba(242,237,228,0.06)',
        tooltipBg: style.getPropertyValue('--tooltip-bg').trim() || '#2A2723',
        border: style.getPropertyValue('--border-strong').trim() || 'rgba(242,237,228,0.16)',
        irisDot: style.getPropertyValue('--iris-dot').trim() || '199, 182, 155'
    };
}

function syncThemeUI() {
    const theme = document.documentElement.getAttribute('data-theme') || 'dark';
    const icon = document.getElementById('themeToggleIcon');
    const meta = document.querySelector('meta[name="theme-color"]');
    if (icon) icon.setAttribute('href', theme === 'dark' ? '#i-sun' : '#i-moon');
    if (meta) meta.setAttribute('content', theme === 'dark' ? '#141311' : '#F4F1EA');
}

function toggleTheme() {
    const root = document.documentElement;
    const current = root.getAttribute('data-theme') || 'dark';
    const next = current === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('deepfake_theme', next); } catch (e) {}
    syncThemeUI();
    renderSessionChart();
    if (lastComparisonData) renderBenchmarkChart(lastComparisonData);
}

function syncMotionUI() {
    const reduced = document.documentElement.getAttribute('data-motion') === 'reduced';
    const label = document.getElementById('motionStateLabel');
    if (label) label.textContent = reduced ? 'Reduced' : 'Auto';
}

function toggleMotion() {
    const root = document.documentElement;
    const isReduced = root.getAttribute('data-motion') === 'reduced';
    if (isReduced) {
        root.removeAttribute('data-motion');
        try { localStorage.setItem('deepfake_motion', 'auto'); } catch (e) {}
        showToast('Motion restored', 'Interactive canvas and transitions enabled.');
    } else {
        root.setAttribute('data-motion', 'reduced');
        try { localStorage.setItem('deepfake_motion', 'reduced'); } catch (e) {}
        showToast('Reduced motion', 'Animations and canvas rotation paused.');
    }
    syncMotionUI();
}

function toggleMobileSidebar() {
    const sidebar = document.getElementById('appSidebar');
    const backdrop = document.getElementById('mobileBackdrop');
    if (!sidebar || !backdrop) return;
    const isOpen = sidebar.classList.toggle('mobile-open');
    backdrop.classList.toggle('open', isOpen);
}

function showToast(title, message = '', isAlert = false) {
    const stack = document.getElementById('toastStack');
    if (!stack) return;
    const toast = document.createElement('div');
    toast.className = 'toast' + (isAlert ? ' alert' : '');
    toast.innerHTML = `
        <svg class="ico" aria-hidden="true"><use href="${isAlert ? '#i-alert' : '#i-check'}"/></svg>
        <div>
            <div class="tt">${title}</div>
            ${message ? `<div class="tm">${message}</div>` : ''}
        </div>
    `;
    stack.appendChild(toast);
    setTimeout(() => {
        toast.classList.add('out');
        setTimeout(() => toast.remove(), 300);
    }, 3400);
}

// 2. DOM REFERENCES
const DOM = {
    errorCard: document.getElementById('error-card'),
    errorMessage: document.getElementById('error-message'),
    closeErrorBtn: document.getElementById('close-error-btn'),

    uploadStage: document.getElementById('upload-stage'),
    dropZone: document.getElementById('drop-zone'),
    fileInput: document.getElementById('file-input'),
    batchFileInput: document.getElementById('batch-file-input'),
    uploadPrompt: document.getElementById('upload-prompt'),
    previewContainer: document.getElementById('upload-preview-container'),
    previewImg: document.getElementById('upload-preview-img'),
    filenameText: document.getElementById('upload-filename'),
    changeFileBtn: document.getElementById('change-file-btn'),
    analyzeBtn: document.getElementById('analyze-btn'),
    batchUploadBtn: document.getElementById('batch-upload-btn'),
    loadingSpinner: document.getElementById('loading-spinner'),
    loadingTitle: document.getElementById('loading-title'),

    resultPanel: document.getElementById('result-panel'),
    resFilenameSub: document.getElementById('res-filename-sub'),
    resOrigImg: document.getElementById('res-orig-img'),
    resGradcamImg: document.getElementById('res-gradcam-img'),
    resVerdictBadge: document.getElementById('res-verdict-badge'),
    resVerdictHeadline: document.getElementById('res-verdict-headline'),
    resGauge: document.getElementById('res-gauge'),
    resGaugeFill: document.getElementById('res-gauge-fill'),
    resScorePct: document.getElementById('res-score-pct'),
    resBarFill: document.getElementById('res-bar-fill'),
    resRawScore: document.getElementById('res-raw-score'),
    resTimeTaken: document.getElementById('res-time-taken'),
    accordionTriggerBtn: document.getElementById('accordion-trigger-btn'),
    accordionContentText: document.getElementById('accordion-content-text'),
    resetDetectorBtn: document.getElementById('reset-detector-btn'),

    batchPanel: document.getElementById('batch-panel'),
    batchHeading: document.getElementById('batch-heading'),
    batchResultsContainer: document.getElementById('batch-results-container'),
    batchSummaryText: document.getElementById('batch-summary-text'),
    batchResetBtn: document.getElementById('batch-reset-btn'),

    historySection: document.getElementById('history-section'),
    historyCountBadge: document.getElementById('history-count-badge'),
    clearHistoryBtn: document.getElementById('clear-history-btn'),
    historyRow: document.getElementById('history-row'),
    historyPlaceholder: document.getElementById('history-placeholder'),

    kpiSessionScans: document.getElementById('kpiSessionScans'),
    kpiSessionSplit: document.getElementById('kpiSessionSplit'),
    kpiLastLatency: document.getElementById('kpiLastLatency'),

    // Train Page
    trainBtn: document.getElementById('start-training-btn'),
    trainModelSelect: document.getElementById('model-select'),
    datasetStatusCard: document.getElementById('dataset-status-card'),
    datasetStatusIcon: document.getElementById('dataset-status-icon'),
    datasetStatusTitle: document.getElementById('dataset-status-title'),
    datasetStatusSubtitle: document.getElementById('dataset-status-subtitle'),
    datasetToggleHeader: document.getElementById('dataset-toggle-header'),
    datasetInstructionsBox: document.getElementById('dataset-instructions-box'),
    progressCard: document.getElementById('progress-card'),
    progressBarFill: document.getElementById('progress-bar-fill'),
    progressStatusLabel: document.getElementById('progress-status-label'),
    progressEpochLabel: document.getElementById('progress-epoch-label'),
    stepPhase1: document.getElementById('step-phase1'),
    stepPhase2: document.getElementById('step-phase2'),
    logTerminal: document.getElementById('log-terminal'),
    trainResultsCard: document.getElementById('results-card'),
    resValAcc: document.getElementById('res-val-acc'),
    resValLoss: document.getElementById('res-val-loss'),
    curvesImg: document.getElementById('curves-img'),
    benchmarkRows: document.getElementById('benchmark-rows'),
    benchmarkTable: document.getElementById('benchmark-table'),

    // Evaluate Page
    evalModelSelect: document.getElementById('model-select'),
    runEvalBtn: document.getElementById('run-eval-btn'),
    evalLoading: document.getElementById('eval-loading'),
    metricsPanel: document.getElementById('metrics-panel'),
    noModelsWarning: document.getElementById('no-models-warning'),
    metricAccuracy: document.getElementById('metric-accuracy'),
    metricPrecision: document.getElementById('metric-precision'),
    metricRecall: document.getElementById('metric-recall'),
    metricF1: document.getElementById('metric-f1'),
    metricAuc: document.getElementById('metric-auc'),
    cmImg: document.getElementById('cm-img'),
    cmDl: document.getElementById('cm-dl'),
    rocImg: document.getElementById('roc-img'),
    rocDl: document.getElementById('roc-dl'),
    tc07Status: document.getElementById('tc07-status'),
    visualChartContainer: document.getElementById('visual-chart-container'),
    comparisonRows: document.getElementById('comparison-rows')
};

// 3. STATE
const STATE = {
    isAnalyzing: false,
    currentFile: null,
    batchFiles: [],
    pollingInterval: null,
    historyLocalStorageKey: 'deepfake_detector_history_cache'
};

function displayError(msg) {
    if (DOM.errorCard && DOM.errorMessage) {
        DOM.errorMessage.textContent = msg;
        DOM.errorCard.classList.remove('hidden');
        DOM.errorCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    showToast('Operation error', msg, true);
}

function hideError() {
    if (DOM.errorCard) DOM.errorCard.classList.add('hidden');
}

if (DOM.closeErrorBtn) DOM.closeErrorBtn.addEventListener('click', hideError);

// 4. FORENSIC DOT-SPHERE CANVAS (DisasterNet-inspired restrained visual)
function initForensicCanvas() {
    const canvas = document.getElementById('forensicCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let rotY = 0.4;
    let rotX = 0.25;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    const points = [];
    const total = 260;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < total; i++) {
        const y = 1 - (i / (total - 1)) * 2;
        const r = Math.sqrt(1 - y * y);
        const theta = goldenAngle * i;
        points.push({
            x: Math.cos(theta) * r,
            y,
            z: Math.sin(theta) * r,
            isAlert: i % 11 === 0 || i % 17 === 0
        });
    }

    function resize() {
        const rect = canvas.parentElement.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.max(1, Math.floor(rect.width * dpr));
        canvas.height = Math.max(1, Math.floor(rect.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    canvas.addEventListener('pointerdown', (e) => {
        dragging = true;
        lastX = e.clientX;
        lastY = e.clientY;
    });
    window.addEventListener('pointerup', () => { dragging = false; });
    window.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        rotY += (e.clientX - lastX) * 0.008;
        rotX += (e.clientY - lastY) * 0.008;
        lastX = e.clientX;
        lastY = e.clientY;
    });

    function draw() {
        const rect = canvas.parentElement.getBoundingClientRect();
        const w = rect.width;
        const h = rect.height;
        ctx.clearRect(0, 0, w, h);

        const colors = getThemeColors();
        const radius = Math.min(w, h) * 0.39;
        const cx = w * 0.5;
        const cy = h * 0.48;

        const reduced = document.documentElement.getAttribute('data-motion') === 'reduced';
        if (!dragging && !reduced) {
            rotY += 0.0032;
        }

        const cosY = Math.cos(rotY);
        const sinY = Math.sin(rotY);
        const cosX = Math.cos(rotX);
        const sinX = Math.sin(rotX);

        const projected = points.map((p) => {
            const x1 = p.x * cosY - p.z * sinY;
            const z1 = p.z * cosY + p.x * sinY;
            const y2 = p.y * cosX - z1 * sinX;
            const z2 = z1 * cosX + p.y * sinX;
            const scale = 1 / (2.6 - z2);
            return {
                sx: cx + x1 * radius * scale * 1.9,
                sy: cy + y2 * radius * scale * 1.9,
                z: z2,
                isAlert: p.isAlert
            };
        }).sort((a, b) => a.z - b.z);

        for (const pt of projected) {
            const alpha = Math.max(0.14, (pt.z + 1.2) / 2.2);
            const size = pt.isAlert ? (pt.z > 0 ? 2.6 : 1.7) : (pt.z > 0 ? 1.8 : 1.2);
            ctx.beginPath();
            ctx.arc(pt.sx, pt.sy, size, 0, Math.PI * 2);
            if (pt.isAlert) {
                ctx.fillStyle = colors.alert;
                ctx.globalAlpha = Math.min(0.95, alpha + 0.15);
            } else {
                ctx.fillStyle = `rgba(${colors.irisDot}, ${alpha.toFixed(2)})`;
                ctx.globalAlpha = 1;
            }
            ctx.fill();
        }
        ctx.globalAlpha = 1;
        requestAnimationFrame(draw);
    }

    resize();
    window.addEventListener('resize', resize);
    requestAnimationFrame(draw);
}

// 5. UPLOAD HANDLING & SINGLE INFERENCE
if (DOM.dropZone) {
    DOM.dropZone.addEventListener('click', (e) => {
        if (e.target !== DOM.fileInput && e.target !== DOM.changeFileBtn) {
            DOM.fileInput.click();
        }
    });
    DOM.fileInput.addEventListener('click', (e) => e.stopPropagation());
    DOM.batchFileInput.addEventListener('click', (e) => e.stopPropagation());

    ['dragenter', 'dragover'].forEach((name) => {
        DOM.dropZone.addEventListener(name, (e) => {
            e.preventDefault();
            e.stopPropagation();
            DOM.dropZone.classList.add('dragover');
        });
    });
    ['dragleave', 'drop'].forEach((name) => {
        DOM.dropZone.addEventListener(name, (e) => {
            e.preventDefault();
            e.stopPropagation();
            DOM.dropZone.classList.remove('dragover');
        });
    });
    DOM.dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length > 1) {
            handleBatchUpload(Array.from(e.dataTransfer.files).slice(0, 5));
        } else if (e.dataTransfer.files.length === 1) {
            handleSingleFileSelect(e.dataTransfer.files[0]);
        }
    });
    DOM.fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleSingleFileSelect(e.target.files[0]);
    });
    DOM.changeFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetDetector();
    });
}

function handleSingleFileSelect(file) {
    hideError();
    const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    if (!allowed.includes(file.type)) {
        displayError('Invalid format. Please upload JPG, PNG, or WEBP.');
        resetDetector();
        return;
    }
    if (file.size > 10 * 1024 * 1024) {
        displayError('File exceeds 10MB limit.');
        resetDetector();
        return;
    }

    STATE.currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        DOM.previewImg.src = e.target.result;
        DOM.filenameText.textContent = file.name;
        DOM.uploadPrompt.classList.add('hidden');
        DOM.previewContainer.classList.remove('hidden');
        DOM.analyzeBtn.removeAttribute('disabled');
    };
    reader.readAsDataURL(file);
}

function setResultPanel(item, fromCache = false) {
    const isReal = item.label === 'REAL';
    DOM.resultPanel.classList.remove('hidden');
    DOM.batchPanel.classList.add('hidden');

    if (DOM.resFilenameSub) {
        DOM.resFilenameSub.textContent = `${item.filename || 'Uploaded image'} · Grad-CAM spatial activation`;
    }
    DOM.resOrigImg.src = 'data:image/png;base64,' + (item.original_b64 || '');
    DOM.resGradcamImg.src = 'data:image/png;base64,' + (item.gradcam_b64 || '');

    if (DOM.resGauge) {
        DOM.resGauge.classList.toggle('is-fake', !isReal);
    }
    if (DOM.resGaugeFill) {
        const pct = Math.max(0, Math.min(100, item.confidence || 0));
        DOM.resGaugeFill.style.strokeDashoffset = (326.73 * (1 - pct / 100)).toFixed(2);
    }

    if (isReal) {
        DOM.resVerdictBadge.className = 'verdict-real';
        DOM.resVerdictBadge.textContent = '✓ AUTHENTIC';
        if (DOM.resVerdictHeadline) DOM.resVerdictHeadline.textContent = 'No synthetic manipulation markers found.';
        DOM.resBarFill.className = 'confidence-bar-fill real';
        DOM.accordionContentText.textContent = 'The selected convolutional model found consistent natural texture and gradient patterns across the frame.';
    } else {
        DOM.resVerdictBadge.className = 'verdict-fake';
        DOM.resVerdictBadge.textContent = '⚠ DEEPFAKE DETECTED';
        if (DOM.resVerdictHeadline) DOM.resVerdictHeadline.textContent = 'Synthetic generation artifacts detected.';
        DOM.resBarFill.className = 'confidence-bar-fill fake';
        DOM.accordionContentText.textContent = 'Grad-CAM highlights high-gradient activation regions consistent with synthetic blending or GAN/diffusion artifacts.';
    }

    DOM.resRawScore.textContent = `${(item.raw_score ?? 0).toFixed(4)}`;
    if (fromCache) {
        DOM.resTimeTaken.textContent = 'Cached session';
    } else {
        const ms = item.response_time_ms || 0;
        DOM.resTimeTaken.textContent = `${ms} ms`;
        if (DOM.kpiLastLatency) DOM.kpiLastLatency.textContent = `${ms}ms`;
        const engLat = document.getElementById('engineLatency');
        if (engLat) engLat.textContent = `${ms} ms`;
    }

    animateProgressAndText(item.confidence || 0, DOM.resBarFill, DOM.resScorePct);
    DOM.resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

if (DOM.analyzeBtn) {
    DOM.analyzeBtn.addEventListener('click', () => {
        if (!STATE.currentFile || STATE.isAnalyzing) return;

        STATE.isAnalyzing = true;
        hideError();
        DOM.analyzeBtn.setAttribute('disabled', 'true');
        DOM.batchUploadBtn.setAttribute('disabled', 'true');
        DOM.loadingSpinner.classList.remove('hidden');
        DOM.loadingTitle.textContent = 'Running CNN inference & Grad-CAM…';

        const fd = new FormData();
        fd.append('image', STATE.currentFile);
        const modelSelect = document.getElementById('model-select-infer');
        if (modelSelect) fd.append('model_name', modelSelect.value);

        fetch('/predict', { method: 'POST', body: fd })
            .then((res) => {
                if (!res.ok) return res.json().then((d) => { throw new Error(d.error || 'Server inference error.'); });
                return res.json();
            })
            .then((data) => {
                STATE.isAnalyzing = false;
                DOM.loadingSpinner.classList.add('hidden');
                DOM.analyzeBtn.removeAttribute('disabled');
                DOM.batchUploadBtn.removeAttribute('disabled');

                const entry = {
                    label: data.label,
                    confidence: data.confidence,
                    raw_score: data.raw_score,
                    gradcam_b64: data.gradcam_b64,
                    original_b64: data.original_b64,
                    response_time_ms: data.response_time_ms,
                    timestamp: Date.now() / 1000,
                    filename: data.filename
                };
                setResultPanel(entry, false);
                saveToLocalHistory(entry);
                loadHistory();
                showToast(
                    data.label === 'REAL' ? 'Authentic image' : 'Deepfake detected',
                    `${data.filename} · ${data.confidence.toFixed(1)}% confidence`,
                    data.label !== 'REAL'
                );
            })
            .catch((err) => {
                STATE.isAnalyzing = false;
                DOM.loadingSpinner.classList.add('hidden');
                DOM.analyzeBtn.removeAttribute('disabled');
                DOM.batchUploadBtn.removeAttribute('disabled');
                displayError(err.message || 'Prediction failed.');
            });
    });
}

function animateProgressAndText(targetVal, elementBar, elementText, duration = 900) {
    let start = null;
    function step(timestamp) {
        if (!start) start = timestamp;
        const progress = timestamp - start;
        const current = Math.min((progress / duration) * targetVal, targetVal);
        if (elementBar) elementBar.style.width = current + '%';
        if (elementText) elementText.textContent = current.toFixed(1) + '%';
        if (progress < duration) {
            window.requestAnimationFrame(step);
        } else {
            if (elementBar) elementBar.style.width = targetVal + '%';
            if (elementText) elementText.textContent = targetVal.toFixed(1) + '%';
        }
    }
    window.requestAnimationFrame(step);
}

// 6. BATCH UPLOAD
if (DOM.batchUploadBtn) {
    DOM.batchUploadBtn.addEventListener('click', () => DOM.batchFileInput.click());
    DOM.batchFileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleBatchUpload(Array.from(e.target.files).slice(0, 5));
        }
    });
}

function handleBatchUpload(files) {
    hideError();
    STATE.batchFiles = files;
    DOM.analyzeBtn.setAttribute('disabled', 'true');
    DOM.batchUploadBtn.setAttribute('disabled', 'true');
    DOM.loadingSpinner.classList.remove('hidden');

    const results = [];
    function runNext(index) {
        if (index >= files.length) {
            renderBatchResults(results);
            return;
        }
        DOM.loadingTitle.textContent = `Analyzing image ${index + 1} of ${files.length}…`;
        const fd = new FormData();
        fd.append('image', files[index]);
        const modelSelect = document.getElementById('model-select-infer');
        if (modelSelect) fd.append('model_name', modelSelect.value);

        const localUrl = URL.createObjectURL(files[index]);
        fetch('/predict', { method: 'POST', body: fd })
            .then((res) => {
                if (!res.ok) return res.json().then((d) => { throw new Error(d.error || `HTTP ${res.status}`); });
                return res.json();
            })
            .then((data) => {
                if (data.error) throw new Error(data.error);
                const entry = {
                    filename: files[index].name,
                    label: data.label,
                    confidence: data.confidence,
                    original_b64: data.original_b64,
                    gradcam_b64: data.gradcam_b64,
                    raw_score: data.raw_score,
                    timestamp: Date.now() / 1000,
                    thumbnailUrl: localUrl
                };
                results.push(entry);
                saveToLocalHistory(entry);
                runNext(index + 1);
            })
            .catch((err) => {
                results.push({
                    filename: files[index].name,
                    label: 'ERROR',
                    confidence: 0,
                    error: err.message || 'Prediction failed',
                    thumbnailUrl: localUrl
                });
                runNext(index + 1);
            });
    }
    runNext(0);
}

function renderBatchResults(results) {
    DOM.loadingSpinner.classList.add('hidden');
    DOM.analyzeBtn.removeAttribute('disabled');
    DOM.batchUploadBtn.removeAttribute('disabled');
    DOM.resultPanel.classList.add('hidden');
    DOM.batchPanel.classList.remove('hidden');

    DOM.batchHeading.textContent = `Batch results (${results.length} images)`;
    DOM.batchResultsContainer.innerHTML = '';

    let realCount = 0;
    let fakeCount = 0;

    results.forEach((item) => {
        const isReal = item.label === 'REAL';
        const isFake = item.label === 'DEEPFAKE';
        const isError = item.label === 'ERROR';
        if (isReal) realCount++;
        else if (isFake) fakeCount++;

        const card = document.createElement('div');
        card.className = 'batch-item-card';
        const labelClass = isReal ? 'verdict-real' : isError ? 'verdict-error' : 'verdict-fake';
        const imgUrl = item.thumbnailUrl || (item.original_b64 ? 'data:image/png;base64,' + item.original_b64 : '');

        const subInfoHtml = isError
            ? `<span class="${labelClass}">${item.error || 'ERROR'}</span>`
            : `
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="${labelClass}">${item.label}</span>
                    <span class="mono" style="font-size:12.5px;font-weight:500;">${item.confidence.toFixed(1)}%</span>
                </div>
                <div class="confidence-bar-track" style="height:5px;margin-top:8px;">
                    <div class="confidence-bar-fill ${isReal ? 'real' : 'fake'}" style="width:${item.confidence}%;"></div>
                </div>
            `;

        card.innerHTML = `
            <img class="batch-thumb" src="${imgUrl}" alt="Thumbnail" />
            <div class="batch-info">
                <span class="batch-filename" title="${item.filename}">${item.filename}</span>
                ${subInfoHtml}
            </div>
        `;
        DOM.batchResultsContainer.appendChild(card);
    });

    DOM.batchSummaryText.textContent = `${realCount} Authentic · ${fakeCount} Deepfake detected`;
    loadHistory();
    showToast('Batch triage complete', `${realCount} authentic, ${fakeCount} deepfake`);
}

// 7. SESSION HISTORY & DOUGHNUT CHART
function getLocalHistory() {
    try {
        const stored = localStorage.getItem(STATE.historyLocalStorageKey);
        const parsed = stored ? JSON.parse(stored) : [];
        return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
        return [];
    }
}

function saveToLocalHistory(entry) {
    const localHistory = getLocalHistory();
    if (localHistory.some((item) => item.timestamp === entry.timestamp)) return;
    localHistory.unshift(entry);
    try {
        localStorage.setItem(STATE.historyLocalStorageKey, JSON.stringify(localHistory.slice(0, 10)));
    } catch (e) {}
}

function loadHistory() {
    const localHistory = getLocalHistory();
    const realCount = localHistory.filter((x) => x.label === 'REAL').length;
    const fakeCount = localHistory.filter((x) => x.label === 'DEEPFAKE').length;

    if (DOM.kpiSessionScans) DOM.kpiSessionScans.textContent = String(localHistory.length);
    if (DOM.kpiSessionSplit) DOM.kpiSessionSplit.textContent = `${realCount} authentic · ${fakeCount} fake`;
    renderSessionChart(realCount, fakeCount);

    if (!DOM.historyRow) return;
    DOM.historyRow.querySelectorAll('.history-card').forEach((c) => c.remove());

    if (localHistory.length === 0) {
        DOM.historyPlaceholder.classList.remove('hidden');
        DOM.historyCountBadge.textContent = '0';
        return;
    }

    DOM.historyPlaceholder.classList.add('hidden');
    DOM.historyCountBadge.textContent = String(localHistory.length);

    localHistory.forEach((item) => {
        if (!item || !item.original_b64) return;
        const card = document.createElement('div');
        card.className = 'history-card';
        const isReal = item.label === 'REAL';
        card.innerHTML = `
            <img class="history-thumb" src="data:image/png;base64,${item.original_b64}" alt="Thumb" />
            <div class="history-details">
                <span class="history-verdict" style="color:${isReal ? 'var(--ok-text)' : 'var(--alert-text)'};">
                    ${isReal ? 'AUTHENTIC' : 'DEEPFAKE'}
                </span>
                <span class="mono" style="font-size:12.5px;font-weight:500;">${item.confidence ? item.confidence.toFixed(1) : '0.0'}%</span>
                <span class="history-meta">${formatTimeAgo(item.timestamp)}</span>
            </div>
        `;
        card.addEventListener('click', () => setResultPanel(item, true));
        DOM.historyRow.appendChild(card);
    });
}

function renderSessionChart(realArg, fakeArg) {
    const canvas = document.getElementById('chartSessionSplit');
    if (!canvas || typeof Chart === 'undefined') return;
    const history = getLocalHistory();
    const realCount = typeof realArg === 'number' ? realArg : history.filter((x) => x.label === 'REAL').length;
    const fakeCount = typeof fakeArg === 'number' ? fakeArg : history.filter((x) => x.label === 'DEEPFAKE').length;
    const hasData = realCount + fakeCount > 0;
    const c = getThemeColors();

    if (CHARTS.sessionSplit) CHARTS.sessionSplit.destroy();
    CHARTS.sessionSplit = new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: hasData ? ['Authentic', 'Deepfake'] : ['No scans yet'],
            datasets: [{
                data: hasData ? [realCount, fakeCount] : [1],
                backgroundColor: hasData ? [c.ok, c.alert] : [c.grid],
                borderColor: c.surface,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '68%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: c.text3, boxWidth: 10, padding: 14 }
                },
                tooltip: {
                    enabled: hasData,
                    backgroundColor: c.tooltipBg,
                    titleColor: c.text,
                    bodyColor: c.text,
                    borderColor: c.border,
                    borderWidth: 1
                }
            }
        }
    });
}

if (DOM.clearHistoryBtn) {
    DOM.clearHistoryBtn.addEventListener('click', () => {
        localStorage.removeItem(STATE.historyLocalStorageKey);
        fetch('/clear-history', { method: 'POST' })
            .then(() => {
                loadHistory();
                showToast('Session cleared', 'Local scan history removed.');
            });
    });
}

function formatTimeAgo(timestamp) {
    const diff = Math.floor(Date.now() / 1000 - timestamp);
    if (diff < 60) return 'Just now';
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    return `${Math.floor(diff / 3600)}h ago`;
}

// 8. RESET & ACCORDION
function resetDetector() {
    STATE.currentFile = null;
    STATE.batchFiles = [];
    if (DOM.fileInput) DOM.fileInput.value = '';
    if (DOM.batchFileInput) DOM.batchFileInput.value = '';
    if (DOM.uploadPrompt) DOM.uploadPrompt.classList.remove('hidden');
    if (DOM.previewContainer) DOM.previewContainer.classList.add('hidden');
    if (DOM.analyzeBtn) DOM.analyzeBtn.setAttribute('disabled', 'true');
    if (DOM.batchUploadBtn) DOM.batchUploadBtn.removeAttribute('disabled');
    if (DOM.resultPanel) DOM.resultPanel.classList.add('hidden');
    if (DOM.batchPanel) DOM.batchPanel.classList.add('hidden');
    hideError();
}

if (DOM.resetDetectorBtn) DOM.resetDetectorBtn.addEventListener('click', resetDetector);
if (DOM.batchResetBtn) DOM.batchResetBtn.addEventListener('click', resetDetector);

if (DOM.accordionTriggerBtn) {
    DOM.accordionTriggerBtn.addEventListener('click', () => {
        const isVisible = DOM.accordionContentText.style.display === 'block';
        DOM.accordionContentText.style.display = isVisible ? 'none' : 'block';
        DOM.accordionTriggerBtn.classList.toggle('open', !isVisible);
    });
}

// 9. TRAIN PAGE
if (DOM.trainModelSelect && DOM.datasetStatusCard) {
    fetch('/dataset-status')
        .then((res) => res.json())
        .then((data) => {
            DOM.datasetStatusCard.className = 'panel dataset-card ' + (data.found ? 'found' : 'not-found');
            DOM.datasetStatusIcon.textContent = data.found ? 'Ready' : 'Missing';
            DOM.datasetStatusTitle.textContent = data.found ? 'Dataset detected' : 'Dataset not found';
            DOM.datasetStatusSubtitle.textContent = data.found
                ? `${data.train_real} Real · ${data.train_fake} Fake training images found`
                : 'Click to view folder structure instructions';
            if (data.found) DOM.trainBtn.removeAttribute('disabled');
            else DOM.trainBtn.setAttribute('disabled', 'true');
        });

    DOM.datasetToggleHeader.addEventListener('click', () => {
        const isCollapsed = DOM.datasetInstructionsBox.style.display === 'block';
        DOM.datasetInstructionsBox.style.display = isCollapsed ? 'none' : 'block';
        DOM.datasetToggleHeader.classList.toggle('open', !isCollapsed);
    });

    loadBenchmarksTable();
}

function loadBenchmarksTable() {
    if (!DOM.benchmarkRows) return;
    const configBenchmarks = {
        efficientnetb0:   { accuracy: 0.96, precision: 0.96, recall: 0.96, f1: 0.96 },
        efficientnetb4:   { accuracy: 0.97, precision: 0.97, recall: 0.97, f1: 0.97 },
        mobilenetv3large: { accuracy: 0.94, precision: 0.94, recall: 0.94, f1: 0.94 },
        densenet121:      { accuracy: 0.93, precision: 0.93, recall: 0.93, f1: 0.93 },
        densenet201:      { accuracy: 0.93, precision: 0.93, recall: 0.93, f1: 0.93 },
        densenet169:      { accuracy: 0.93, precision: 0.93, recall: 0.93, f1: 0.93 },
        resnet50:         { accuracy: 0.92, precision: 0.92, recall: 0.92, f1: 0.92 },
        vgg16:            { accuracy: 0.90, precision: 0.91, recall: 0.90, f1: 0.90 },
        vgg19:            { accuracy: 0.88, precision: 0.88, recall: 0.88, f1: 0.88 },
        custom_cnn:       { accuracy: 0.90, precision: 0.90, recall: 0.90, f1: 0.90 }
    };

    fetch('/model-files')
        .then((res) => res.json())
        .then((data) => {
            const trained = data.trained_models || [];
            DOM.benchmarkRows.innerHTML = '';
            for (const [model, m] of Object.entries(configBenchmarks)) {
                const tr = document.createElement('tr');
                if (model === 'efficientnetb0') tr.className = 'best-model-row';
                const hasTrained = trained.includes(model);
                tr.innerHTML = `
                    <td><strong>${model.toUpperCase()}</strong></td>
                    <td class="mono">${(m.accuracy * 100).toFixed(1)}%</td>
                    <td class="mono">${(m.precision * 100).toFixed(1)}%</td>
                    <td class="mono">${(m.recall * 100).toFixed(1)}%</td>
                    <td class="mono">${(m.f1 * 100).toFixed(1)}%</td>
                    <td><span class="${hasTrained ? 'verdict-real' : 'pill-badge'}">${hasTrained ? 'Trained' : 'Baseline'}</span></td>
                `;
                DOM.benchmarkRows.appendChild(tr);
            }
        });
}

if (DOM.trainBtn) {
    fetch('/train-status')
        .then((res) => res.json())
        .then((data) => {
            if (data.is_training) {
                showTrainingState();
                startPollingStatus();
            }
        });

    DOM.trainBtn.addEventListener('click', () => {
        const modelName = DOM.trainModelSelect.value;
        DOM.trainBtn.setAttribute('disabled', 'true');
        DOM.trainModelSelect.setAttribute('disabled', 'true');
        hideError();

        fetch('/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_name: modelName })
        })
            .then((res) => res.json())
            .then((data) => {
                if (data.error) {
                    displayError(data.error);
                    DOM.trainBtn.removeAttribute('disabled');
                    DOM.trainModelSelect.removeAttribute('disabled');
                } else {
                    showTrainingState();
                    startPollingStatus();
                    showToast('Training launched', `Running ${modelName} pipeline`);
                }
            });
    });
}

function showTrainingState() {
    DOM.progressCard.classList.remove('hidden');
    DOM.trainResultsCard.classList.add('hidden');
}

function startPollingStatus() {
    if (STATE.pollingInterval) clearInterval(STATE.pollingInterval);
    STATE.pollingInterval = setInterval(() => {
        fetch('/train-status')
            .then((res) => res.json())
            .then((data) => {
                if (data.last_log) {
                    DOM.logTerminal.innerHTML = '';
                    data.last_log.split('\n').forEach((line) => {
                        const div = document.createElement('div');
                        if (line.includes('Epoch') || line.includes('epoch')) div.className = 'log-epoch';
                        else if (line.includes('Error') || line.includes('Failed')) div.className = 'log-error';
                        else div.className = 'log-info';
                        div.textContent = line;
                        DOM.logTerminal.appendChild(div);
                    });
                    DOM.logTerminal.scrollTop = DOM.logTerminal.scrollHeight;
                }

                DOM.progressStatusLabel.textContent = data.progress;
                DOM.progressEpochLabel.textContent = data.epoch_str;
                if (data.progress.includes('Phase 2')) {
                    DOM.stepPhase1.className = 'phase-step completed';
                    DOM.stepPhase2.className = 'phase-step active';
                } else if (data.progress.includes('Completed')) {
                    DOM.stepPhase1.className = 'phase-step completed';
                    DOM.stepPhase2.className = 'phase-step completed';
                }
                DOM.progressBarFill.style.width = '100%';

                if (!data.is_training) {
                    clearInterval(STATE.pollingInterval);
                    STATE.pollingInterval = null;
                    DOM.trainBtn.removeAttribute('disabled');
                    DOM.trainModelSelect.removeAttribute('disabled');
                    DOM.trainResultsCard.classList.remove('hidden');
                    DOM.curvesImg.src = `/models/${data.current_model}_curves.png?t=` + Date.now();
                    document.getElementById('results-success-banner').textContent =
                        `Training Complete · models/${data.current_model}_final.keras`;
                    loadBenchmarksTable();
                }
            });
    }, 3000);
}

// 10. EVALUATION PAGE
if (DOM.evalModelSelect && DOM.runEvalBtn) {
    loadTrainedModelsSelect();
}

function loadTrainedModelsSelect() {
    fetch('/model-files')
        .then((res) => res.json())
        .then((data) => {
            const models = data.trained_models || [];
            DOM.evalModelSelect.innerHTML = '';

            if (models.length === 0) {
                const opt = document.createElement('option');
                opt.textContent = 'No trained models found in models/';
                opt.disabled = true;
                opt.selected = true;
                DOM.evalModelSelect.appendChild(opt);
                DOM.runEvalBtn.setAttribute('disabled', 'true');
                DOM.noModelsWarning.classList.remove('hidden');
            } else {
                DOM.noModelsWarning.classList.add('hidden');
                DOM.runEvalBtn.removeAttribute('disabled');
                models.forEach((model) => {
                    const opt = document.createElement('option');
                    opt.value = model;
                    opt.textContent = `${model.toUpperCase()} (Trained)`;
                    DOM.evalModelSelect.appendChild(opt);
                });
            }
            loadComparisonLeaderboard();
        });
}

if (DOM.runEvalBtn) {
    DOM.runEvalBtn.addEventListener('click', () => {
        const modelName = DOM.evalModelSelect.value;
        if (!modelName) return;

        DOM.runEvalBtn.setAttribute('disabled', 'true');
        DOM.evalLoading.classList.remove('hidden');
        DOM.metricsPanel.classList.add('hidden');
        hideError();

        fetch('/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_name: modelName })
        })
            .then((res) => res.json())
            .then((data) => {
                DOM.evalLoading.classList.add('hidden');
                DOM.runEvalBtn.removeAttribute('disabled');
                if (data.error) {
                    displayError(data.error);
                    return;
                }
                DOM.metricsPanel.classList.remove('hidden');
                countUpMetric(DOM.metricAccuracy, data.accuracy * 100, '%');
                countUpMetric(DOM.metricPrecision, data.precision * 100, '%');
                countUpMetric(DOM.metricRecall, data.recall * 100, '%');
                countUpMetric(DOM.metricF1, data.f1 * 100, '%');
                countUpMetric(DOM.metricAuc, data.auc, '', 3);

                const cmUrl = `/static-model/${modelName}/confusion_matrix?t=` + Date.now();
                const rocUrl = `/static-model/${modelName}/roc_curve?t=` + Date.now();
                DOM.cmImg.src = cmUrl;
                DOM.cmDl.href = cmUrl;
                DOM.rocImg.src = rocUrl;
                DOM.rocDl.href = rocUrl;

                if (data.accuracy >= 0.90 && DOM.tc07Status) {
                    DOM.tc07Status.className = 'tc-badge pass';
                    DOM.tc07Status.textContent = 'Pass';
                }
                loadComparisonLeaderboard();
                showToast('Evaluation complete', `${modelName.toUpperCase()} · ${(data.accuracy * 100).toFixed(1)}% accuracy`);
            })
            .catch(() => {
                DOM.evalLoading.classList.add('hidden');
                DOM.runEvalBtn.removeAttribute('disabled');
                displayError('Evaluation network error.');
            });
    });
}

function countUpMetric(element, target, suffix = '', decimals = 1) {
    const duration = 900;
    const startTime = performance.now();
    function animate(currentTime) {
        const progress = Math.min((currentTime - startTime) / duration, 1);
        element.textContent = (progress * target).toFixed(decimals) + suffix;
        if (progress < 1) requestAnimationFrame(animate);
        else element.textContent = target.toFixed(decimals) + suffix;
    }
    requestAnimationFrame(animate);
}

function loadComparisonLeaderboard() {
    if (!DOM.comparisonRows) return;
    fetch('/model-comparison')
        .then((res) => res.json())
        .then((data) => {
            if (!Array.isArray(data)) return;
            lastComparisonData = data;
            DOM.comparisonRows.innerHTML = '';
            DOM.visualChartContainer.innerHTML = '';

            data.forEach((item) => {
                const tr = document.createElement('tr');
                const isTrained = item.status === 'Trained';
                tr.innerHTML = `
                    <td><strong>${item.model_name.toUpperCase()}</strong></td>
                    <td><span class="${isTrained ? 'verdict-real' : 'pill-badge'}">${item.status}</span></td>
                    <td class="mono">${(item.accuracy * 100).toFixed(1)}%</td>
                    <td class="mono">${(item.precision * 100).toFixed(1)}%</td>
                    <td class="mono">${(item.recall * 100).toFixed(1)}%</td>
                    <td class="mono">${(item.f1 * 100).toFixed(1)}%</td>
                    <td class="mono">${item.auc.toFixed(3)}</td>
                `;
                DOM.comparisonRows.appendChild(tr);

                const barRow = document.createElement('div');
                barRow.className = 'chart-row';
                barRow.innerHTML = `
                    <span class="chart-label">${item.model_name}</span>
                    <div class="chart-track">
                        <div class="chart-fill" style="width:${item.accuracy * 100}%; background:${isTrained ? 'var(--ok)' : 'var(--sand)'};"></div>
                    </div>
                    <span class="chart-val">${(item.accuracy * 100).toFixed(1)}%</span>
                `;
                DOM.visualChartContainer.appendChild(barRow);
            });

            renderBenchmarkChart(data);
        });
}

function renderBenchmarkChart(data) {
    const canvas = document.getElementById('chartBenchmark');
    if (!canvas || typeof Chart === 'undefined') return;
    const c = getThemeColors();
    if (CHARTS.benchmark) CHARTS.benchmark.destroy();

    CHARTS.benchmark = new Chart(canvas, {
        type: 'bar',
        data: {
            labels: data.map((d) => d.model_name.toUpperCase()),
            datasets: [
                {
                    label: 'Accuracy (%)',
                    data: data.map((d) => +(d.accuracy * 100).toFixed(1)),
                    backgroundColor: c.sand,
                    borderRadius: 4
                },
                {
                    label: 'F1-Score (%)',
                    data: data.map((d) => +(d.f1 * 100).toFixed(1)),
                    backgroundColor: c.ok,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { color: c.text3, font: { size: 11 } }, grid: { display: false } },
                y: { min: 70, max: 100, ticks: { color: c.text3 }, grid: { color: c.grid } }
            },
            plugins: {
                legend: { labels: { color: c.text3, boxWidth: 10 } },
                tooltip: {
                    backgroundColor: c.tooltipBg,
                    titleColor: c.text,
                    bodyColor: c.text,
                    borderColor: c.border,
                    borderWidth: 1
                }
            }
        }
    });
}

// 11. HEALTH PROBE & INIT
function probeEngineHealth() {
    const t0 = performance.now();
    fetch('/api/health')
        .then((r) => r.json())
        .then((d) => {
            const ms = Math.round(performance.now() - t0);
            const dot = document.getElementById('engineStatusDot');
            const text = document.getElementById('engineStatusText');
            const lat = document.getElementById('engineLatency');
            if (dot) dot.classList.remove('offline');
            if (text) text.textContent = d.status === 'ok' ? 'Inference online' : 'Degraded';
            if (lat) lat.textContent = `${ms} ms`;
        })
        .catch(() => {
            const dot = document.getElementById('engineStatusDot');
            const text = document.getElementById('engineStatusText');
            if (dot) dot.classList.add('offline');
            if (text) text.textContent = 'Offline';
        });
}

function loadTrainedModelsIndex() {
    const modelSelect = document.getElementById('model-select-infer');
    if (!modelSelect) return;
    fetch('/model-files')
        .then((res) => res.json())
        .then((data) => {
            const trained = data.trained_models || [];
            Array.from(modelSelect.options).forEach((opt) => {
                const val = opt.value;
                if (trained.includes(val)) {
                    opt.textContent = val === 'efficientnetb0'
                        ? 'EfficientNet-B0 (Fast · Default · Trained)'
                        : `${opt.textContent.replace(' (Trained)', '')} (Trained)`;
                }
            });
        });
}

function sortTableRows(column, dir) {
    const tableBody = document.getElementById('benchmark-rows');
    if (!tableBody) return;
    const rows = Array.from(tableBody.querySelectorAll('tr'));
    const colIndexMap = { model: 0, accuracy: 1, precision: 2, recall: 3, f1: 4 };
    const colIndex = colIndexMap[column];

    rows.sort((a, b) => {
        let valA = a.querySelectorAll('td')[colIndex].textContent.trim();
        let valB = b.querySelectorAll('td')[colIndex].textContent.trim();
        if (column !== 'model') {
            valA = parseFloat(valA.replace('%', ''));
            valB = parseFloat(valB.replace('%', ''));
        }
        if (valA < valB) return dir === 'asc' ? -1 : 1;
        if (valA > valB) return dir === 'asc' ? 1 : -1;
        return 0;
    });

    tableBody.innerHTML = '';
    rows.forEach((r) => tableBody.appendChild(r));
}

document.addEventListener('DOMContentLoaded', () => {
    syncThemeUI();
    syncMotionUI();
    initForensicCanvas();
    loadHistory();
    loadTrainedModelsIndex();
    probeEngineHealth();

    if (DOM.benchmarkTable) {
        let currentSortDir = 'desc';
        DOM.benchmarkTable.querySelectorAll('th.sortable').forEach((h) => {
            h.addEventListener('click', () => {
                const col = h.getAttribute('data-col');
                currentSortDir = currentSortDir === 'desc' ? 'asc' : 'desc';
                sortTableRows(col, currentSortDir);
            });
        });
    }
});
