/* ═══════════════════════════════════════════════════════════
   DMS Dashboard — Real-time Engine
   ═══════════════════════════════════════════════════════════ */

const API_BASE = 'http://localhost:8000';
const WS_URL = 'ws://localhost:8000/ws';

// ── State ─────────────────────────────────────────────────

const state = {
    connected: false,
    ws: null,
    startTime: Date.now(),
    perclosHistory: [],
    alertHistory: [],
    latestEvent: null,
    reconnectAttempts: 0,
    maxReconnects: 50,
    reconnectDelay: 2000,
};

// ── DOM References ────────────────────────────────────────

const dom = {
    connectionBadge: document.getElementById('connectionBadge'),
    uptime: document.getElementById('uptime'),
    riskBanner: document.getElementById('riskBanner'),
    riskLevel: document.getElementById('riskLevel'),
    riskScore: document.getElementById('riskScore'),
    perclosValue: document.getElementById('perclosValue'),
    latencyValue: document.getElementById('latencyValue'),
    microsleepCount: document.getElementById('microsleepCount'),
    phoneCount: document.getElementById('phoneCount'),
    alertCount: document.getElementById('alertCount'),
    faceStatus: document.getElementById('faceStatus'),
    perclosChart: document.getElementById('perclosChart'),
    perclosTrend: document.getElementById('perclosTrend'),
    alertFeed: document.getElementById('alertFeed'),
    genaiContent: document.getElementById('genaiContent'),
    generateBtn: document.getElementById('generateBtn'),
};

// ── Risk Colors ───────────────────────────────────────────

const RISK_COLORS = {
    NONE: '#10b981',
    LOW: '#10b981',
    MEDIUM: '#f59e0b',
    HIGH: '#f97316',
    CRITICAL: '#ef4444',
};

// ── WebSocket Connection ──────────────────────────────────

function connect() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) return;

    try {
        state.ws = new WebSocket(WS_URL);

        state.ws.onopen = () => {
            state.connected = true;
            state.reconnectAttempts = 0;
            updateConnectionUI(true);
            console.log('[WS] Connected');
        };

        state.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                handleEvent(data);
            } catch (e) {
                console.warn('[WS] Parse error:', e);
            }
        };

        state.ws.onclose = () => {
            state.connected = false;
            updateConnectionUI(false);
            console.log('[WS] Disconnected');
            scheduleReconnect();
        };

        state.ws.onerror = (error) => {
            console.warn('[WS] Error:', error);
        };
    } catch (e) {
        console.warn('[WS] Connection failed:', e);
        scheduleReconnect();
    }
}

function scheduleReconnect() {
    if (state.reconnectAttempts >= state.maxReconnects) {
        console.log('[WS] Max reconnection attempts reached');
        return;
    }

    state.reconnectAttempts++;
    const delay = Math.min(state.reconnectDelay * state.reconnectAttempts, 10000);
    setTimeout(connect, delay);
}

function updateConnectionUI(connected) {
    const badge = dom.connectionBadge;
    const label = badge.querySelector('.label');

    if (connected) {
        badge.classList.add('connected');
        label.textContent = 'Connected';
    } else {
        badge.classList.remove('connected');
        label.textContent = 'Reconnecting...';
    }
}

// ── Event Handler ─────────────────────────────────────────

function handleEvent(data) {
    state.latestEvent = data;

    // Update risk banner
    updateRiskBanner(data);

    // Update metrics
    updateMetrics(data);

    // Update PERCLOS chart
    if (data.driver_state && data.driver_state.perclos !== undefined) {
        addPerclosPoint(data.driver_state.perclos);
    }

    // Process alerts
    if (data.alerts && data.alerts.length > 0) {
        for (const alert of data.alerts) {
            addAlert(alert);
        }
    }
}

// ── Risk Banner ───────────────────────────────────────────

function updateRiskBanner(data) {
    const level = data.risk_level || 'NONE';
    const score = data.risk_score || 0;
    const perclos = data.driver_state?.perclos || 0;
    const latency = data.latency_ms || 0;

    // Update text
    dom.riskLevel.textContent = level;
    dom.riskScore.textContent = score.toFixed(1);
    dom.perclosValue.textContent = perclos.toFixed(3);
    dom.latencyValue.textContent = `${latency.toFixed(0)}ms`;

    // Update color
    dom.riskLevel.style.color = RISK_COLORS[level] || RISK_COLORS.NONE;

    // Update banner class for animation
    dom.riskBanner.className = 'risk-banner';
    if (level === 'HIGH' || level === 'CRITICAL') {
        dom.riskBanner.classList.add(`risk-${level}`);
    } else if (level === 'MEDIUM') {
        dom.riskBanner.classList.add('risk-MEDIUM');
    }
}

// ── Metrics Cards ─────────────────────────────────────────

function updateMetrics(data) {
    const ds = data.driver_state;

    if (ds) {
        dom.microsleepCount.textContent = ds.microsleep_count || 0;
        dom.phoneCount.textContent = ds.phone_event_count || 0;

        // Pulse animation on change
        if (ds.microsleep_count > 0) {
            triggerPulse('cardMicrosleeps');
        }
        if (ds.phone_event_count > 0) {
            triggerPulse('cardPhone');
        }
    }

    // Alert count
    dom.alertCount.textContent = state.alertHistory.length;

    // Face status
    if (data.has_driver) {
        dom.faceStatus.textContent = 'Detected';
        dom.faceStatus.style.color = '#10b981';
    } else if (data.status === 'no_face') {
        dom.faceStatus.textContent = 'No Face';
        dom.faceStatus.style.color = '#f59e0b';
    } else {
        dom.faceStatus.textContent = '—';
        dom.faceStatus.style.color = '';
    }
}

function triggerPulse(cardId) {
    const card = document.getElementById(cardId);
    if (!card) return;
    card.classList.remove('alert-active');
    void card.offsetWidth; // Force reflow
    card.classList.add('alert-active');
}

// ── PERCLOS Chart ─────────────────────────────────────────

const CHART_MAX_POINTS = 150;
const PERCLOS_THRESHOLD = 0.40;

function addPerclosPoint(value) {
    state.perclosHistory.push(value);
    if (state.perclosHistory.length > CHART_MAX_POINTS) {
        state.perclosHistory.shift();
    }
    drawPerclosChart();
    updatePerclosTrend(value);
}

function drawPerclosChart() {
    const canvas = dom.perclosChart;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const rect = canvas.parentElement.getBoundingClientRect();

    // Handle high-DPI displays
    const dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const data = state.perclosHistory;
    const padding = { top: 10, right: 10, bottom: 25, left: 40 };
    const chartW = w - padding.left - padding.right;
    const chartH = h - padding.top - padding.bottom;

    // Clear
    ctx.clearRect(0, 0, w, h);

    if (data.length < 2) return;

    // Y-axis: 0 to 1.0
    const yMax = 1.0;
    const toX = (i) => padding.left + (i / (CHART_MAX_POINTS - 1)) * chartW;
    const toY = (v) => padding.top + (1 - v / yMax) * chartH;

    // Grid lines
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    for (let v = 0; v <= 1; v += 0.2) {
        const y = toY(v);
        ctx.beginPath();
        ctx.moveTo(padding.left, y);
        ctx.lineTo(w - padding.right, y);
        ctx.stroke();

        // Y-axis labels
        ctx.fillStyle = '#64748b';
        ctx.font = '10px Inter, sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText(v.toFixed(1), padding.left - 6, y + 3);
    }

    // Threshold line
    const thresholdY = toY(PERCLOS_THRESHOLD);
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.5)';
    ctx.lineWidth = 1;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padding.left, thresholdY);
    ctx.lineTo(w - padding.right, thresholdY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Area fill (gradient under line)
    const startIdx = CHART_MAX_POINTS - data.length;
    const gradient = ctx.createLinearGradient(0, padding.top, 0, h - padding.bottom);
    const lastVal = data[data.length - 1];
    const lineColor = lastVal > PERCLOS_THRESHOLD ? '#ef4444' : '#3b82f6';

    gradient.addColorStop(0, lineColor + '30');
    gradient.addColorStop(1, lineColor + '00');

    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.moveTo(toX(startIdx), h - padding.bottom);
    for (let i = 0; i < data.length; i++) {
        ctx.lineTo(toX(startIdx + i), toY(data[i]));
    }
    ctx.lineTo(toX(startIdx + data.length - 1), h - padding.bottom);
    ctx.closePath();
    ctx.fill();

    // Line
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < data.length; i++) {
        const x = toX(startIdx + i);
        const y = toY(data[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Current value dot
    if (data.length > 0) {
        const lastX = toX(startIdx + data.length - 1);
        const lastY = toY(lastVal);

        ctx.fillStyle = lineColor;
        ctx.beginPath();
        ctx.arc(lastX, lastY, 4, 0, Math.PI * 2);
        ctx.fill();

        // Glow
        ctx.fillStyle = lineColor + '40';
        ctx.beginPath();
        ctx.arc(lastX, lastY, 8, 0, Math.PI * 2);
        ctx.fill();
    }
}

function updatePerclosTrend(value) {
    const badge = dom.perclosTrend;
    if (value > 0.45) {
        badge.textContent = 'Drowsy';
        badge.className = 'panel-badge danger';
    } else if (value > 0.30) {
        badge.textContent = 'Fatigued';
        badge.className = 'panel-badge warning';
    } else {
        badge.textContent = 'Alert';
        badge.className = 'panel-badge';
    }
}

// ── Alert Feed ────────────────────────────────────────────

function addAlert(alert) {
    state.alertHistory.push(alert);

    const feed = dom.alertFeed;

    // Remove empty placeholder
    const empty = feed.querySelector('.alert-empty');
    if (empty) empty.remove();

    // Create alert item
    const item = document.createElement('div');
    item.className = `alert-item ${alert.severity || 'WARNING'}`;

    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-US', {
        hour12: false,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
    });

    item.innerHTML = `
        <span class="alert-time">${timeStr}</span>
        <span class="alert-message">${alert.message || alert.alert_type}</span>
    `;

    // Insert at top
    feed.insertBefore(item, feed.firstChild);

    // Keep max 50 items
    while (feed.children.length > 50) {
        feed.removeChild(feed.lastChild);
    }

    // Update counter
    dom.alertCount.textContent = state.alertHistory.length;
    triggerPulse('cardAlerts');
}

function clearAlertFeed() {
    const feed = dom.alertFeed;
    feed.innerHTML = '<div class="alert-empty">No alerts yet. Monitoring...</div>';
    state.alertHistory = [];
    dom.alertCount.textContent = '0';
}

// ── GenAI Summary ─────────────────────────────────────────

async function requestGenAISummary() {
    const btn = dom.generateBtn;
    btn.disabled = true;
    btn.textContent = 'Generating...';

    try {
        const response = await fetch(`${API_BASE}/genai/summary`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ recent_events: 100 }),
        });

        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data = await response.json();
        renderGenAIResult(data);
    } catch (e) {
        dom.genaiContent.innerHTML = `
            <div class="genai-placeholder" style="color: var(--accent-amber);">
                ⚠ Could not connect to backend. Make sure the API server is running at ${API_BASE}
            </div>
        `;
    } finally {
        btn.disabled = false;
        btn.textContent = 'Generate Summary';
    }
}

function renderGenAIResult(data) {
    const recs = (data.recommendations || [])
        .map(r => `<li>${r}</li>`)
        .join('');

    dom.genaiContent.innerHTML = `
        <div class="genai-result">
            <p class="genai-summary">${data.summary}</p>
            <div class="genai-risk ${data.risk_assessment}">
                Risk Assessment: ${data.risk_assessment}
            </div>
            ${recs ? `<ul class="genai-recommendations">${recs}</ul>` : ''}
        </div>
    `;
}

// ── Uptime Timer ──────────────────────────────────────────

function updateUptime() {
    const elapsed = Math.floor((Date.now() - state.startTime) / 1000);
    const hours = String(Math.floor(elapsed / 3600)).padStart(2, '0');
    const minutes = String(Math.floor((elapsed % 3600) / 60)).padStart(2, '0');
    const seconds = String(elapsed % 60).padStart(2, '0');
    dom.uptime.textContent = `${hours}:${minutes}:${seconds}`;
}

// ── Initialization ────────────────────────────────────────

function init() {
    console.log('[DMS] Dashboard initializing...');

    // Start WebSocket
    connect();

    // Start uptime timer
    setInterval(updateUptime, 1000);

    // Handle resize for chart
    window.addEventListener('resize', () => {
        if (state.perclosHistory.length > 0) {
            drawPerclosChart();
        }
    });

    // Demo mode: simulate data if no backend
    if (window.location.search.includes('demo=true')) {
        startDemoMode();
    }

    console.log('[DMS] Dashboard ready');
}

// ── Demo Mode (for testing without backend) ───────────────

function startDemoMode() {
    console.log('[DMS] Starting demo mode...');
    updateConnectionUI(true);

    let tick = 0;
    setInterval(() => {
        tick++;

        // Simulate escalating drowsiness
        const phase = (tick % 200) / 200;
        let perclos;
        if (phase < 0.5) {
            perclos = 0.1 + phase * 0.6 + (Math.random() - 0.5) * 0.05;
        } else {
            perclos = 0.4 - (phase - 0.5) * 0.6 + (Math.random() - 0.5) * 0.05;
        }
        perclos = Math.max(0, Math.min(1, perclos));

        const riskScore = perclos > 0.4 ? perclos * 8 : perclos * 3;
        let riskLevel = 'NONE';
        if (riskScore > 5) riskLevel = 'HIGH';
        else if (riskScore > 2.5) riskLevel = 'MEDIUM';
        else if (riskScore > 1) riskLevel = 'LOW';

        const event = {
            timestamp: Date.now() / 1000,
            status: 'ok',
            faces_detected: 1,
            has_driver: true,
            driver_state: {
                perclos: perclos,
                microsleep_count: Math.floor(tick / 80),
                phone_event_count: Math.floor(tick / 120),
                session_id: 'demo-session',
            },
            risk_score: riskScore,
            risk_level: riskLevel,
            alerts: [],
            latency_ms: 15 + Math.random() * 10,
        };

        // Occasional alerts
        if (perclos > 0.45 && tick % 30 === 0) {
            event.alerts.push({
                alert_type: 'DROWSY',
                severity: 'CRITICAL',
                message: `HIGH DROWSINESS: PERCLOS=${perclos.toFixed(2)}`,
            });
        } else if (perclos > 0.35 && tick % 20 === 0) {
            event.alerts.push({
                alert_type: 'DROWSY',
                severity: 'WARNING',
                message: `Drowsiness detected: PERCLOS=${perclos.toFixed(2)}`,
            });
        }

        handleEvent(event);
    }, 200);
}

// ── Start ─────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
