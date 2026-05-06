# DMS — Production Driver Monitoring System

> Real-time drowsiness, distraction, and phone usage detection with AI behavioral coaching.

![DMS Dashboard Demo](assets/demo.webp)

---

Built as a production-grade driver safety system targeting edge deployment at 15+ FPS, featuring temporal state intelligence (PERCLOS, microsleep detection), multi-stage alerting with cooldowns, a WebSocket-powered analytics dashboard, and Gemini AI-driven behavioral summaries.

---

## Architecture

```
Camera → CaptureWorker → FrameBuffer(1) → InferenceWorker
                                                ↓
                                        DMSPipeline.process()
                                                ↓
                              ┌──────────────────────────────────┐
                              │ 1. Face Detection (YOLOv8-Face)  │
                              │ 2. Driver Isolation (Selector)   │
                              │ 3. Eye Classification (CNN/EAR)  │
                              │ 4. Phone Detection (YOLOv8)      │
                              │ 5. State Tracking (PERCLOS/EMA)  │
                              │ 6. Risk Scoring (Weighted)       │
                              │ 7. Alert Generation (Cooldown)   │
                              └──────────────────────────────────┘
                                                ↓
                                     EventBridge (async queue)
                                                ↓
                              ┌──────────────────────────────────┐
                              │       FastAPI Backend            │
                              │  WebSocket │ REST │ GenAI        │
                              └──────────────────────────────────┘
                                                ↓
                              ┌──────────────────────────────────┐
                              │      Analytics Dashboard         │
                              │  PERCLOS Chart │ Alerts │ AI     │
                              └──────────────────────────────────┘
```

## Features

| Feature | Implementation | Detail |
|---------|---------------|--------|
| **Face Detection** | YOLOv8-Face | Ultralytics + ONNX dual backend, 5-point landmark extraction |
| **Driver Isolation** | Spatial Scoring | Weighted size + center proximity for multi-face scenarios |
| **Eye State** | CNN + EAR Heuristic | Model-based with automatic fallback to intensity variance |
| **Phone Detection** | YOLOv8 + Proximity | Only alerts when phone is near driver's face |
| **PERCLOS** | Sliding Window + EMA | 30s window with exponential smoothing for noise rejection |
| **Microsleep** | Sustained Closure | Detects eye closures ≥ 1.5 seconds |
| **Risk Scoring** | Weighted Composite | PERCLOS, microsleeps, phone, distraction with breakdowns |
| **Alerting** | Per-Type Cooldowns | Prevents spam with configurable cooldown per alert type |
| **Dashboard** | Canvas + WebSocket | Real-time PERCLOS chart, alert feed, metric cards |
| **GenAI** | Gemini API | Behavioral coaching summaries with rule-based fallback |

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/rajveer100704/EdgeDMS.git
cd EdgeDMS
pip install -r requirements.txt

# 2. Start backend + dashboard
python -m src.backend.server

# 3. Open dashboard
#    Demo mode: http://localhost:8000/dashboard?demo=true
#    Live mode: http://localhost:8000/dashboard

# 4. Start pipeline (separate terminal)
python -m src.main --source 0          # Webcam
python -m src.main --source video.mp4  # Video file

# 5. Run tests
python -m pytest tests/ -v
```

## 📊 Benchmarking & Production Validation

The system features a comprehensive benchmarking and observability suite designed for production-grade validation.

### Performance Baselines (Target Hardware)

**Test Environment**: AMD Ryzen 5 7530U | 16GB RAM | Windows 11 | ONNX 1.16.1

| Metric | Target | Hard Max | ONNX (CPU) | Ultralytics (CPU) |
|--------|--------|----------|------------|-------------------|
| **FPS (E2E)** | ≥ 10 | - | **177.3** | 152.8 |
| **p95 Latency** | ≤ 200ms | ≤ 300ms | **0.26ms** | 0.38ms |
| **SLA Violations** | 0% | < 1% | 0% | 0% |
| **Memory Growth** | < 10MB/hr | < 50MB/hr | < 1MB/hr | < 1MB/hr |

### Running the Validation Suite

To run the full suite (Unit Tests, Standard Benchmarks, Failure Injection, and Plot Generation) with one command:
```bash
python run_validation.py
```

Or run individual components:
```bash
python benchmark.py      # Performance & Resilience tests
python plot_benchmarks.py # Manual plot regeneration
```

### 🎮 Interactive Demo
If you don't have a camera or the specific model files, you can run the system in **Demo Mode**. This uses mock detectors and synthetic data to showcase the system's logic and UI:
```bash
python demo.py
```
*Controls: Toggle Drowsiness ('d'), Phone ('p'), No-Face ('n'), or Stress ('s').*

### Visual Observability

#### Latency Stability
End-to-end latency remains predictable and well within the safety bounds, even under synthetic load.
![Latency Curve](assets/latency_curve.png)

#### Resource Usage
Zero upward drift in memory or CPU confirms the stability of the long-run session state.
![System Resources](assets/system_resources.png)

To manually regenerate plots:
```bash
python plot_benchmarks.py
```

### Acceptance Criteria
The system is formally validated against the [Production Acceptance Criteria](benchmarks/acceptance_criteria.md).

## Edge Case Resilience

| Test | Status |
|------|--------|
| Zero-size frame | ✅ |
| Single-pixel frame | ✅ |
| 4K (3840×2160) frame | ✅ |
| PERCLOS empty state | ✅ |
| PERCLOS reset mid-session | ✅ |
| 100 rapid session resets | ✅ |
| Extreme cooldown (999999s) | ✅ |
| Extreme state values | ✅ |
| EMA edge values | ✅ |
| 4-thread concurrent stress | ✅ |

## Project Structure

```
EdgeDMS/
├── assets/                      # Demo videos and documentation visuals
├── benchmarks/                  # Performance reports and raw metrics
│   ├── plots/                   # Visual trend analysis
│   └── acceptance_criteria.md   # Formal production SLAs
├── configs/
│   └── dms_config.yaml          # All thresholds, paths, feature flags
├── dashboard/
│   ├── index.html               # Dashboard markup
│   ├── styles.css               # Premium dark-mode theme
│   └── app.js                   # WebSocket client + PERCLOS chart
├── models/                      # Model artifacts (.onnx)
├── src/
│   ├── backend/
│   │   ├── app.py               # FastAPI (WebSocket, REST, GenAI)
│   │   ├── event_bridge.py      # Pipeline → API async connector
│   │   ├── server.py            # Server launcher
│   │   └── summarizer/
│   │       ├── base.py          # SummaryGenerator interface
│   │       └── gemini_provider.py  # Gemini API + fallback
│   ├── detection/
│   │   ├── preprocessing.py     # Letterbox, tensor prep, scaling
│   │   ├── driver_selector.py   # Spatial driver isolation
│   │   ├── face_landmark_detector.py  # YOLOv8-Face (2 backends)
│   │   ├── eye_classifier.py    # CNN + EAR heuristic
│   │   └── phone_detector.py    # Phone + proximity filter
│   ├── dms/
│   │   ├── perclos.py           # PERCLOS + EMASmoother
│   │   ├── state_tracker.py     # Session-level state machine
│   │   ├── risk_scorer.py       # Weighted risk computation
│   │   └── alert_engine.py      # Cooldown-based alerting
│   ├── inference/
│   │   ├── types.py             # InferenceInput/Output
│   │   ├── base.py              # InferenceBackend ABC
│   │   ├── onnx_backend.py      # ONNX Runtime backend
│   │   ├── factory.py           # Health-aware backend factory
│   │   └── registry.py          # Multi-model registry
│   ├── pipeline/
│   │   ├── buffer.py            # Thread-safe FrameBuffer
│   │   ├── capture.py           # CaptureWorker thread
│   │   ├── worker.py            # InferenceWorker thread
│   │   ├── manager.py           # StreamManager lifecycle
│   │   └── dms_pipeline.py      # 7-stage orchestrator
│   ├── utils/
│   │   ├── config.py            # YAML config loader
│   │   ├── logger.py            # Structured logging
│   │   ├── metrics.py           # LatencyTracker, FPSCounter
│   │   └── viz.py               # HUD overlay renderer
│   └── main.py                  # CLI entry point
└── tests/
    ├── test_core.py             # 35 core infrastructure tests
    ├── test_detection.py        # 26 detection layer tests
    ├── test_backend.py          # 18 backend + GenAI tests
    └── stress_test.py           # 10K frame stress + edge cases
```

## Design Decisions

### Why Lossy Buffering?
The FrameBuffer has `size=1`. If inference is slow, old frames are **dropped, not queued**. In safety-critical systems, acting on stale data is worse than missing a frame. The system always processes the freshest available frame.

### Why Heuristic Fallback?
The eye classifier works without a trained model using intensity variance analysis (bright sclera + dark iris = open eye). This means the system produces meaningful output from day one, even before model training is complete.

### Why Per-Type Cooldowns?
Most CV demos fire alerts every frame. That's useless in production. The AlertEngine enforces separate cooldowns per alert type (drowsy, phone, distraction, microsleep), preventing dashboard spam while ensuring critical alerts are never missed.

### Why Gemini API (not local LLM)?
The GenAI layer transforms structured data → natural language (not open-ended generation). A local LLM would compete with the CV pipeline for CPU/GPU resources. Gemini API provides fast, deterministic output with zero local compute cost. The architecture supports swapping to a local provider via the `SummaryGenerator` interface.

## Configuration

All parameters are externalized in `configs/dms_config.yaml`:

```yaml
capture_fps: 15
detection:
  face_model: "models/yolov8n-face.onnx"
  eye_model: "models/eye_classifier.onnx"
  phone_model: "models/phone_detector.onnx"
  face_confidence: 0.5
  eye_heuristic_fallback: true
intelligence:
  perclos_window: 30.0
  perclos_threshold: 0.40
  microsleep_min_sec: 1.5
  ema_alpha: 0.2
alerting:
  cooldown_seconds: 5.0
  perclos_warning: 0.30
  perclos_critical: 0.45
```

## Test Coverage

```
79 passed in 3.32s

test_core.py       — 35 tests (types, PERCLOS, state, risk, alerts, buffer, config)
test_detection.py  — 26 tests (preprocess, selector, eye, phone, pipeline, metrics)
test_backend.py    — 18 tests (store, endpoints, GenAI fallback, models)
stress_test.py     — 10K frames + 10 edge cases
```

## License

MIT
