
# DMS Production Acceptance Criteria

This document defines the formal Service Level Agreements (SLAs) and performance baselines required for production deployment of the Driver Monitoring System (DMS).

## 1. Performance Targets

| Metric | Target | Hard Max | Notes |
|--------|--------|----------|-------|
| FPS (End-to-End) | ≥ 10 stable | - | Measured on target hardware (CPU) |
| E2E Latency (p50) | ≤ 100 ms | ≤ 200 ms | Capture-to-Alert reaction time |
| E2E Latency (p99) | ≤ 150 ms | ≤ 300 ms | Tail latency bound |
| Frame Drop Rate | < 20% | < 40% | Under standard operating load |

## 2. Reliability & Stability

| Metric | Requirement | Verification Method |
|--------|-------------|---------------------|
| Continuous Uptime | ≥ 2 Hours | Long-run stress test |
| Memory Growth | < 10 MB / hour | RSS monitoring during stress test |
| Crash Rate | 0.0% | Zero unhandled exceptions |
| Recovery Time | < 2.0 seconds | After transient failure (e.g., camera drop) |

## 3. Resilience Scenarios

| Scenario | Expected Behavior |
|----------|-------------------|
| **Model Failure** | Pipeline continues; specific status (e.g., `no_face`) emitted; no crash. |
| **Camera Drop** | System logs warning; waits for reconnection; no infinite loops. |
| **GenAI Timeout** | Fallback to local rule-based summary; zero impact on core pipeline FPS. |
| **Clock Skew** | PERCLOS remains valid; no negative time calculations. |

## 4. Observability

- [x] Structured JSON logging for all telemetry.
- [x] Per-frame metrics collection (CSV).
- [x] Automated benchmark report generation.
- [x] Visual trend analysis (Plots for Latency, CPU, Memory).

## 5. Verification Checklist

- [ ] Passed Standard Benchmark (10k frames)
- [ ] Passed Failure Injection Suite
- [ ] Passed 2-Hour Stability Run
- [ ] SLA Violations < 1%
