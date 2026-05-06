
# DMS Project Interview Walkthrough Script

This script is designed to help you narrate your project during senior-level engineering interviews at companies like Lytx, NVIDIA, or Tesla.

---

## 1. The Opening (The "Why")
"I built a production-grade Driver Monitoring System designed for edge deployment. My goal wasn't just to build an accurate model, but to engineer a **resilient, observable system** that maintains safety guarantees even under hardware failure or heavy load."

## 2. The Architecture (System Thinking)
"The system is built on a **decoupled, 7-stage pipeline**. I moved away from the typical 'monolithic' CV approach. Why? 
- **Decoupling**: Each stage (face detection, eye classification, risk scoring) has its own latency tracking and error handling.
- **Backpressure**: I implemented a lossy frame buffer with `size=1`. In safety systems, acting on a 200ms-old frame is worse than dropping it. We always process the freshest data."

## 3. Production Hardening (The "Senior" Part)
"One of the key challenges was ensuring **deterministic behavior**.
- I defined an explicit **SLA contract**: 100ms target, 200ms hard max for end-to-end alerts.
- I built a **custom observability layer** that records per-frame telemetry to CSV and generates automated performance trends. This allows us to catch 'tail latency' issues that simple averages hide."

## 4. Resilience & Validation (The "Closer")
"What sets this project apart is the **Failure Injection Suite**. I don't just test if it works when everything is fine.
- I wrote tests that **monkeypatch exceptions** into the detectors and simulate camera disconnects.
- The system uses a **multi-strategy eye classifier** with a CNN primary and a geometric/intensity heuristic fallback. This ensures the system remains operational even in IR or low-light conditions where the CNN might underperform."

## 5. Potential Follow-up Questions & Answers

### Q: "How do you handle memory growth in long-running sessions?"
**A**: "The pipeline is designed to be largely stateless per-frame, with state only persisting in the `StateTracker` window. I validated this with 2-hour stress tests and psutil-based monitoring, confirming memory growth remains under 1MB/hour."

### Q: "Why use a rule-based risk engine instead of an end-to-end ML model for risk?"
**A**: "Explainability is critical in fleet safety. A fleet manager needs to know *why* an alert fired (e.g., 'PERCLOS > 0.4 for 30s'). My weighted composite engine provides a clear audit trail while still allowing for complex behavioral triggers like microsleep spikes."

### Q: "What's the next bottleneck for this system?"
**A**: "Face Re-ID. Currently, the system isolates the driver by spatial location. In a production cabin, we'd need a lightweight recognition layer to ensure we're tracking the same driver across shifts and multi-driver sessions."
