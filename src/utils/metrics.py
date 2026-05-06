"""
Runtime performance metrics for the DMS pipeline.

Tracks FPS, latency distributions, and throughput across the system.
Designed for real-time dashboards and production monitoring.

This is NOT just a counter — it maintains a rolling window of measurements
so you can compute p50/p95/p99 latencies, detect degradation trends,
and feed data to the analytics dashboard.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class LatencyTracker:
    """Rolling window latency tracker with percentile computation.

    Maintains the last N measurements and computes real-time percentiles.
    Window size of 100 covers ~7-10 seconds at 10-15 FPS.
    """

    window_size: int = 100
    _measurements: deque = field(default_factory=lambda: deque(maxlen=100))

    def __post_init__(self):
        self._measurements = deque(maxlen=self.window_size)

    def record(self, latency_ms: float) -> None:
        """Record a latency measurement."""
        self._measurements.append(latency_ms)

    @property
    def p50(self) -> float:
        """Median latency."""
        return self._percentile(50)

    @property
    def p95(self) -> float:
        """95th percentile latency."""
        return self._percentile(95)

    @property
    def p99(self) -> float:
        """99th percentile latency."""
        return self._percentile(99)

    @property
    def avg(self) -> float:
        """Mean latency."""
        if not self._measurements:
            return 0.0
        return sum(self._measurements) / len(self._measurements)

    def _percentile(self, pct: float) -> float:
        """Compute percentile from sorted measurements."""
        if not self._measurements:
            return 0.0
        sorted_vals = sorted(self._measurements)
        idx = int(len(sorted_vals) * pct / 100)
        idx = min(idx, len(sorted_vals) - 1)
        return sorted_vals[idx]

    @property
    def summary(self) -> dict:
        """Full latency summary."""
        return {
            "avg_ms": round(self.avg, 2),
            "p50_ms": round(self.p50, 2),
            "p95_ms": round(self.p95, 2),
            "p99_ms": round(self.p99, 2),
            "samples": len(self._measurements),
        }


class FPSCounter:
    """Real-time FPS counter using a rolling window.

    More accurate than simple frame_count / elapsed because it
    measures instantaneous throughput, not lifetime average.
    """

    def __init__(self, window_seconds: float = 2.0):
        self._timestamps: deque = deque()
        self._window = window_seconds

    def tick(self) -> None:
        """Record a frame timestamp."""
        now = time.perf_counter()
        self._timestamps.append(now)

        # Prune old timestamps
        while (
            self._timestamps
            and now - self._timestamps[0] > self._window
        ):
            self._timestamps.popleft()

    @property
    def fps(self) -> float:
        """Current FPS based on recent frame timestamps."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


class SystemMetrics:
    """Aggregated system-wide performance metrics.

    Tracks latency and FPS for each component (capture, face_detect,
    eye_classify, pipeline_total) independently.
    """

    def __init__(self):
        self.latency: Dict[str, LatencyTracker] = {}
        self.fps: Dict[str, FPSCounter] = {}

    def record_latency(self, component: str, latency_ms: float) -> None:
        """Record a latency measurement for a named component."""
        if component not in self.latency:
            self.latency[component] = LatencyTracker()
        self.latency[component].record(latency_ms)

    def record_fps(self, component: str) -> None:
        """Record an FPS tick for a named component."""
        if component not in self.fps:
            self.fps[component] = FPSCounter()
        self.fps[component].tick()

    @property
    def summary(self) -> dict:
        """Full system metrics summary."""
        return {
            "latency": {
                name: tracker.summary
                for name, tracker in self.latency.items()
            },
            "fps": {
                name: round(counter.fps, 1)
                for name, counter in self.fps.items()
            },
        }
