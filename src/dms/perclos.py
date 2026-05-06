"""
PERCLOS — Percentage of Eye Closure over time.

This is the scientifically validated metric for drowsiness detection
(Wierwille, 1994). It measures the fraction of time eyes are >80% closed
over a sliding window.

Why PERCLOS and not just "eyes closed"?
    - Single-frame eye closure means nothing (blinks are 100-400ms).
    - PERCLOS captures the TREND — gradual fatigue over 30-90 seconds.
    - Threshold of 0.40 = eyes closed 40% of the time → strong drowsiness.

Implementation Details:
    - Sliding window using deque (O(1) append and pop).
    - EMA smoothing on top to prevent jitter from eye tracker noise.
    - Window size is configurable (default 30s = ~450 frames at 15 FPS).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)


class EMASmoother:
    """Exponential Moving Average smoother.

    Reduces jitter in noisy signals (PERCLOS, head pose angles).
    Alpha controls responsiveness:
        - alpha=0.1 → very smooth, slow to react (good for PERCLOS)
        - alpha=0.3 → moderate smoothing
        - alpha=0.5 → fast reaction, less smoothing

    Formula: smoothed = alpha * new_value + (1 - alpha) * prev_smoothed
    """

    def __init__(self, alpha: float = 0.2):
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._value: Optional[float] = None

    def update(self, new_value: float) -> float:
        """Update with a new measurement and return smoothed value."""
        if self._value is None:
            self._value = new_value
        else:
            self._value = self.alpha * new_value + (1 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        """Current smoothed value."""
        return self._value if self._value is not None else 0.0

    def reset(self) -> None:
        """Reset smoother state."""
        self._value = None


class PERCLOS:
    """PERCLOS metric calculator with EMA smoothing.

    Tracks eye closure ratio over a sliding time window and applies
    exponential smoothing to produce a stable drowsiness signal.

    Usage:
        perclos = PERCLOS(window_seconds=30, ema_alpha=0.2)

        # On each frame:
        perclos.update(eye_closed=True, timestamp=now)
        drowsiness = perclos.value         # smoothed PERCLOS
        is_drowsy = perclos.is_drowsy      # threshold check
    """

    def __init__(
        self,
        window_seconds: float = 30.0,
        threshold: float = 0.40,
        ema_alpha: float = 0.2,
    ):
        """Initialize PERCLOS calculator.

        Args:
            window_seconds: Sliding window duration in seconds.
            threshold: PERCLOS value above which driver is considered drowsy.
            ema_alpha: EMA smoothing factor (0.1-0.3 recommended).
        """
        self.window_seconds = window_seconds
        self.threshold = threshold

        # Sliding window: stores (timestamp, is_closed) tuples
        self._window: deque = deque()

        # Smoothing
        self._smoother = EMASmoother(alpha=ema_alpha)

        # Raw and smoothed values
        self._raw_value: float = 0.0
        self._smoothed_value: float = 0.0

        # Stats
        self._total_updates = 0

    def update(self, eye_closed: bool, timestamp: float) -> float:
        """Update PERCLOS with a new eye state observation.

        Args:
            eye_closed: Whether the eyes are closed in the current frame.
            timestamp: Frame timestamp (time.perf_counter).

        Returns:
            Smoothed PERCLOS value (0.0 to 1.0).
        """
        # Add observation
        self._window.append((timestamp, eye_closed))
        self._total_updates += 1

        # Prune expired entries
        cutoff = timestamp - self.window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

        # Compute raw PERCLOS
        if len(self._window) < 2:
            self._raw_value = 0.0
        else:
            closed_count = sum(1 for _, closed in self._window if closed)
            self._raw_value = closed_count / len(self._window)

        # Apply EMA smoothing
        self._smoothed_value = self._smoother.update(self._raw_value)

        return self._smoothed_value

    @property
    def value(self) -> float:
        """Current smoothed PERCLOS value."""
        return self._smoothed_value

    @property
    def raw_value(self) -> float:
        """Current raw (unsmoothed) PERCLOS value."""
        return self._raw_value

    @property
    def is_drowsy(self) -> bool:
        """Whether the current PERCLOS exceeds the drowsiness threshold."""
        return self._smoothed_value > self.threshold

    @property
    def window_fullness(self) -> float:
        """How full the sliding window is (0.0 to 1.0).

        PERCLOS is unreliable until the window is reasonably full.
        Consider waiting until fullness > 0.5 before trusting alerts.
        """
        if not self._window or self._total_updates < 2:
            return 0.0
        span = self._window[-1][0] - self._window[0][0]
        return min(1.0, span / self.window_seconds)

    @property
    def stats(self) -> dict:
        """PERCLOS diagnostic stats."""
        return {
            "raw_perclos": round(self._raw_value, 4),
            "smoothed_perclos": round(self._smoothed_value, 4),
            "is_drowsy": self.is_drowsy,
            "window_size": len(self._window),
            "window_fullness": round(self.window_fullness, 2),
            "total_updates": self._total_updates,
        }

    def reset(self) -> None:
        """Reset all state. Used when driver changes or session restarts."""
        self._window.clear()
        self._smoother.reset()
        self._raw_value = 0.0
        self._smoothed_value = 0.0
        self._total_updates = 0
