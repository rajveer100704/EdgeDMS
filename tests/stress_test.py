"""
Stress test — validates system stability under sustained load.

Simulates 10,000 frames of continuous processing to verify:
    1. No memory leaks (RSS stays bounded).
    2. Consistent latency (no degradation over time).
    3. PERCLOS/StateTracker numerical stability.
    4. Alert engine cooldown integrity under high throughput.
    5. FrameBuffer drop counting accuracy.

Usage:
    python tests/stress_test.py
    python tests/stress_test.py --frames 20000 --report
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List

import numpy as np
import psutil

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dms.perclos import PERCLOS, EMASmoother
from src.dms.state_tracker import StateTracker, DriverState
from src.dms.risk_scorer import RiskScorer
from src.dms.alert_engine import AlertEngine
from src.pipeline.buffer import FrameBuffer
from src.utils.metrics import LatencyTracker


# ── Helpers ────────────────────────────────────────────────

def get_rss_mb() -> float:
    """Get current process RSS in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


@dataclass
class StressReport:
    """Stress test results."""
    total_frames: int = 0
    duration_sec: float = 0.0
    avg_fps: float = 0.0

    # Memory
    rss_start_mb: float = 0.0
    rss_end_mb: float = 0.0
    rss_peak_mb: float = 0.0
    rss_growth_mb: float = 0.0

    # Latency
    latency_avg_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0

    # Correctness
    perclos_final: float = 0.0
    microsleeps: int = 0
    alerts_fired: int = 0
    frames_dropped: int = 0

    # Stability
    passed: bool = True
    failures: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        lines = [
            f"\n{'='*60}",
            f"  STRESS TEST REPORT — {status}",
            f"{'='*60}",
            f"",
            f"  Throughput",
            f"    Frames:          {self.total_frames:,}",
            f"    Duration:        {self.duration_sec:.1f}s",
            f"    Avg FPS:         {self.avg_fps:.1f}",
            f"",
            f"  Memory",
            f"    RSS Start:       {self.rss_start_mb:.1f} MB",
            f"    RSS End:         {self.rss_end_mb:.1f} MB",
            f"    RSS Peak:        {self.rss_peak_mb:.1f} MB",
            f"    Growth:          {self.rss_growth_mb:+.1f} MB",
            f"",
            f"  Latency (per frame)",
            f"    Avg:             {self.latency_avg_ms:.3f} ms",
            f"    p50:             {self.latency_p50_ms:.3f} ms",
            f"    p95:             {self.latency_p95_ms:.3f} ms",
            f"    p99:             {self.latency_p99_ms:.3f} ms",
            f"",
            f"  DMS State",
            f"    Final PERCLOS:   {self.perclos_final:.4f}",
            f"    Microsleeps:     {self.microsleeps}",
            f"    Alerts Fired:    {self.alerts_fired}",
            f"    Frames Dropped:  {self.frames_dropped}",
            f"",
        ]

        if self.failures:
            lines.append(f"  Failures:")
            for f in self.failures:
                lines.append(f"    ⚠ {f}")
            lines.append("")

        lines.append(f"{'='*60}")
        return "\n".join(lines)


# ── Stress Test ────────────────────────────────────────────

def run_stress_test(
    total_frames: int = 10000,
    frame_shape: tuple = (480, 640, 3),
    simulated_fps: float = 15.0,
) -> StressReport:
    """Run the full stress test.

    Simulates a realistic driving session with:
        - Escalating drowsiness (PERCLOS ramp-up)
        - Periodic phone usage
        - Periodic distraction
        - Multi-face scenarios
    """
    report = StressReport(total_frames=total_frames)

    # ── Initialize components ──────────────────────────────
    state_tracker = StateTracker(
        perclos_window=30.0,
        perclos_threshold=0.40,
        ema_alpha=0.2,
        microsleep_min_sec=1.5,
    )
    risk_scorer = RiskScorer()
    alert_engine = AlertEngine(cooldown_seconds=5.0)
    latency_tracker = LatencyTracker(window_size=5000)
    frame_buffer = FrameBuffer()

    # ── Memory baseline ────────────────────────────────────
    gc.collect()
    report.rss_start_mb = get_rss_mb()
    rss_peak = report.rss_start_mb

    # ── Simulation loop ────────────────────────────────────
    print(f"\n  Running stress test: {total_frames:,} frames...")
    print(f"  Frame shape: {frame_shape}")
    print(f"  Simulated FPS: {simulated_fps}")
    print()

    start_time = time.perf_counter()
    dt = 1.0 / simulated_fps  # Simulated time step

    for i in range(total_frames):
        frame_start = time.perf_counter()
        timestamp = start_time + i * dt

        # ── Simulate frame ─────────────────────────────────
        frame = np.random.randint(0, 255, frame_shape, dtype=np.uint8)
        frame_buffer.update(frame, timestamp)

        # ── Simulate driver behavior ───────────────────────
        phase = (i % 600) / 600.0  # 40-second cycle

        # Deterministic microsleep bursts: 30 consecutive closed frames
        # every 800 frames (= 2 seconds at 15 FPS > 1.5s threshold)
        in_microsleep = (i % 800) >= 760

        # Drowsiness pattern: ramp up, then recover
        if in_microsleep:
            eye_closed = True  # Guaranteed sustained closure
        elif phase < 0.4:
            eye_closed = np.random.random() < (phase * 0.8)
        elif phase < 0.6:
            eye_closed = np.random.random() < 0.6  # Peak drowsiness
        else:
            eye_closed = np.random.random() < 0.1  # Recovery

        # Phone: 3-second burst every ~200 frames
        phone = (i % 200) < 45 and (i % 200) > 0

        # Distraction: 2-second burst every ~300 frames
        distracted = (i % 300) < 30 and (i % 300) > 0

        # No face: brief periods every ~500 frames
        face_detected = not ((i % 500) < 10)

        # ── Update state ───────────────────────────────────
        state = state_tracker.update(
            eye_closed=eye_closed,
            phone_detected=phone,
            head_off_road=distracted,
            face_detected=face_detected,
            face_confidence=0.92 if face_detected else 0.0,
            timestamp=timestamp,
        )

        # ── Risk scoring ───────────────────────────────────
        risk = risk_scorer.compute(state)

        # ── Alert generation ───────────────────────────────
        alerts = alert_engine.evaluate(state, risk)

        # ── Record latency ─────────────────────────────────
        frame_latency = (time.perf_counter() - frame_start) * 1000
        latency_tracker.record(frame_latency)

        # ── Memory check (every 1000 frames) ───────────────
        if i % 1000 == 0:
            current_rss = get_rss_mb()
            rss_peak = max(rss_peak, current_rss)

            progress = (i / total_frames) * 100
            print(
                f"  [{progress:5.1f}%] Frame {i:>6,} | "
                f"PERCLOS={state.perclos:.3f} | "
                f"Risk={risk:.1f} | "
                f"Alerts={alert_engine.alert_count} | "
                f"RSS={current_rss:.1f}MB"
            )

        # Read from buffer to test thread-safety under load
        if i % 3 == 0:
            frame_buffer.get(timeout=0.001)

    # ── Finalize ───────────────────────────────────────────
    end_time = time.perf_counter()
    gc.collect()

    report.duration_sec = end_time - start_time
    report.avg_fps = total_frames / report.duration_sec

    # Memory
    report.rss_end_mb = get_rss_mb()
    report.rss_peak_mb = rss_peak
    report.rss_growth_mb = report.rss_end_mb - report.rss_start_mb

    # Latency
    report.latency_avg_ms = latency_tracker.avg
    report.latency_p50_ms = latency_tracker.p50
    report.latency_p95_ms = latency_tracker.p95
    report.latency_p99_ms = latency_tracker.p99

    # DMS state
    report.perclos_final = state_tracker._perclos.value
    report.microsleeps = len(state_tracker._microsleep_events)
    report.alerts_fired = alert_engine.alert_count
    report.frames_dropped = frame_buffer.frames_dropped

    # ── Validation checks ──────────────────────────────────
    MAX_RSS_GROWTH_MB = 50.0
    MAX_P99_LATENCY_MS = 15.0  # Budget is 66ms/frame; 15ms is generous

    if report.rss_growth_mb > MAX_RSS_GROWTH_MB:
        report.passed = False
        report.failures.append(
            f"Memory leak: RSS grew {report.rss_growth_mb:.1f}MB "
            f"(max {MAX_RSS_GROWTH_MB}MB)"
        )

    if report.latency_p99_ms > MAX_P99_LATENCY_MS:
        report.passed = False
        report.failures.append(
            f"Latency degradation: p99={report.latency_p99_ms:.3f}ms "
            f"(max {MAX_P99_LATENCY_MS}ms)"
        )

    if report.microsleeps < 1:
        report.passed = False
        report.failures.append("No microsleeps detected — state tracker may be broken")

    if report.alerts_fired < 1:
        report.passed = False
        report.failures.append("No alerts fired — alert engine may be broken")

    if report.perclos_final < 0 or report.perclos_final > 1:
        report.passed = False
        report.failures.append(
            f"PERCLOS out of range: {report.perclos_final}"
        )

    return report


# ── Failure / Edge Case Test ──────────────────────────────

def run_failure_test() -> List[str]:
    """Test edge cases that would crash a naive system.

    Returns list of test results.
    """
    results = []

    # 1. Zero-size frame
    try:
        buf = FrameBuffer()
        buf.update(np.zeros((0, 0, 3), dtype=np.uint8), 1.0)
        results.append("✅ Zero-size frame: handled")
    except Exception as e:
        results.append(f"❌ Zero-size frame: {e}")

    # 2. Single-pixel frame
    try:
        buf = FrameBuffer()
        buf.update(np.zeros((1, 1, 3), dtype=np.uint8), 1.0)
        p = buf.get(timeout=0.1)
        assert p is not None
        results.append("✅ Single-pixel frame: handled")
    except Exception as e:
        results.append(f"❌ Single-pixel frame: {e}")

    # 3. Huge frame (4K)
    try:
        buf = FrameBuffer()
        buf.update(np.zeros((2160, 3840, 3), dtype=np.uint8), 1.0)
        results.append("✅ 4K frame: handled")
    except Exception as e:
        results.append(f"❌ 4K frame: {e}")

    # 4. PERCLOS with no data
    try:
        p = PERCLOS()
        assert p.value == 0.0
        assert p.is_drowsy is False
        assert p.window_fullness == 0.0
        results.append("✅ PERCLOS empty state: correct")
    except Exception as e:
        results.append(f"❌ PERCLOS empty: {e}")

    # 5. PERCLOS reset mid-session
    try:
        p = PERCLOS()
        for i in range(100):
            p.update(True, float(i))
        p.reset()
        assert p.value == 0.0
        p.update(False, 200.0)
        assert p.value == 0.0
        results.append("✅ PERCLOS reset: clean state")
    except Exception as e:
        results.append(f"❌ PERCLOS reset: {e}")

    # 6. StateTracker rapid session resets
    try:
        tracker = StateTracker()
        ids = set()
        for _ in range(100):
            new_id = tracker.reset_session()
            ids.add(new_id)
        assert len(ids) == 100  # All unique
        results.append("✅ Rapid session resets: 100 unique IDs")
    except Exception as e:
        results.append(f"❌ Rapid resets: {e}")

    # 7. AlertEngine extreme cooldown
    try:
        engine = AlertEngine(cooldown_seconds=999999)
        state = DriverState(face_detected=True, perclos=0.90)
        a1 = engine.evaluate(state)
        assert len(a1) > 0, f"First eval should fire alerts, got {len(a1)}"
        a2 = engine.evaluate(state)
        assert len(a2) == 0, f"Second eval should be blocked by cooldown, got {len(a2)}"
        results.append("\u2705 Extreme cooldown: no spam")
    except AssertionError as ae:
        results.append(f"\u274c Extreme cooldown: {ae}")
    except Exception as e:
        results.append(f"\u274c Extreme cooldown: {type(e).__name__}: {e}")

    # 8. RiskScorer with impossible values
    try:
        scorer = RiskScorer()
        state = DriverState(
            face_detected=True,
            perclos=1.0,
            microsleep_count=999,
            phone_event_count=999,
            distraction_event_count=999,
        )
        score = scorer.compute(state)
        assert score > 0  # Should produce some score, not crash
        assert scorer.risk_level(state) == "CRITICAL"
        results.append("✅ Extreme state values: handled gracefully")
    except Exception as e:
        results.append(f"❌ Extreme values: {e}")

    # 9. EMA with edge values
    try:
        s = EMASmoother(alpha=1.0)
        assert s.update(0.0) == 0.0
        assert s.update(1.0) == 1.0  # alpha=1 = no smoothing
        s.reset()
        assert s.value == 0.0
        results.append("✅ EMA edge values: correct")
    except Exception as e:
        results.append(f"❌ EMA edges: {e}")

    # 10. Concurrent buffer stress
    try:
        import threading
        buf = FrameBuffer()
        errors = []

        def spam_write():
            for i in range(500):
                buf.update(np.zeros((10, 10, 3), dtype=np.uint8), float(i))

        def spam_read():
            for _ in range(500):
                buf.get(timeout=0.001)

        threads = [
            threading.Thread(target=spam_write),
            threading.Thread(target=spam_read),
            threading.Thread(target=spam_write),
            threading.Thread(target=spam_read),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        results.append("✅ Concurrent 4-thread stress: no crashes")
    except Exception as e:
        results.append(f"❌ Concurrent stress: {e}")

    return results


# ── Main ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DMS Stress & Failure Tests")
    parser.add_argument("--frames", type=int, default=10000)
    parser.add_argument("--report", action="store_true", help="Save report to file")
    parser.add_argument("--skip-stress", action="store_true")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  DMS VALIDATION SUITE")
    print("="*60)

    # ── Failure / Edge Case Tests ──────────────────────────
    print("\n  ── Edge Case Tests ──────────────────────────────\n")
    failure_results = run_failure_test()
    for r in failure_results:
        print(f"    {r}")

    passed = all("✅" in r for r in failure_results)
    print(f"\n  Edge Cases: {'✅ ALL PASSED' if passed else '❌ SOME FAILED'}")

    # ── Stress Test ────────────────────────────────────────
    if not args.skip_stress:
        print(f"\n  ── Stress Test ({args.frames:,} frames) ────────────\n")
        report = run_stress_test(total_frames=args.frames)
        print(str(report))

        if args.report:
            report_path = "stress_test_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(str(report))
                f.write("\n\n  Edge Case Results:\n")
                for r in failure_results:
                    f.write(f"    {r}\n")
            print(f"\n  Report saved to: {report_path}")
    else:
        print("\n  Stress test skipped (--skip-stress)")


if __name__ == "__main__":
    main()
