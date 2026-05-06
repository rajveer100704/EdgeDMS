"""
Temporal state tracker — the brain of the DMS.

This is where per-frame signals become actionable intelligence.
Detection tells you what happened. State tracking tells you what it means.

The StateTracker:
    1. Aggregates eye state into PERCLOS (temporal fatigue trend).
    2. Counts microsleeps (eye closure > 1.5 seconds).
    3. Tracks sustained phone usage.
    4. Tracks sustained head-off-road (distraction).
    5. Maintains a session-level risk profile.

State Drift Prevention:
    - On prolonged no-face detection (>90 frames / ~6 seconds),
      the session auto-resets to prevent stale data from a previous
      driver contaminating the new driver's baseline.
    - On driver change (manual reset), all temporal state is cleared.
    - PERCLOS window naturally expires stale observations.

Session Concept:
    Events are grouped by session_id. A session represents a continuous
    driving period. When the driver stops or changes, the session resets.
    This enables trip-level analytics: "Driver had 3 drowsy episodes
    in a 45-minute session."
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .perclos import PERCLOS, EMASmoother

logger = logging.getLogger(__name__)


@dataclass
class MicrosleepEvent:
    """A detected microsleep — eyes closed for > threshold seconds."""

    timestamp: float
    duration_sec: float
    perclos_at_event: float


@dataclass
class DriverState:
    """Snapshot of the driver's current state.

    Produced by StateTracker.update() on every processed frame.
    Consumed by RiskScorer and AlertEngine.
    """

    # Real-time signals
    perclos: float = 0.0
    eye_closed: bool = False
    phone_detected: bool = False
    head_off_road: bool = False

    # Accumulated metrics (session-level)
    microsleep_count: int = 0
    phone_event_count: int = 0
    distraction_event_count: int = 0

    # Durations
    current_eye_closure_sec: float = 0.0
    current_phone_duration_sec: float = 0.0
    current_distraction_duration_sec: float = 0.0

    # Session
    session_id: str = ""
    session_duration_sec: float = 0.0

    # Confidence
    face_detected: bool = True
    face_confidence: float = 0.0


class StateTracker:
    """Temporal driver state aggregator.

    Converts per-frame detections into session-level intelligence.

    Usage:
        tracker = StateTracker()

        # On each processed frame:
        state = tracker.update(
            eye_closed=True,
            phone_detected=False,
            head_off_road=False,
            face_detected=True,
            face_confidence=0.92,
            timestamp=time.perf_counter(),
        )

        print(state.perclos)          # 0.35
        print(state.microsleep_count) # 2
        print(state.session_id)       # "a3f2..."
    """

    def __init__(
        self,
        perclos_window: float = 30.0,
        perclos_threshold: float = 0.40,
        ema_alpha: float = 0.2,
        microsleep_min_sec: float = 1.5,
    ):
        # ── PERCLOS ────────────────────────────────────────────────────
        self._perclos = PERCLOS(
            window_seconds=perclos_window,
            threshold=perclos_threshold,
            ema_alpha=ema_alpha,
        )

        # ── Microsleep detection ───────────────────────────────────────
        self._microsleep_min_sec = microsleep_min_sec
        self._eye_closure_start: Optional[float] = None
        self._microsleep_events: List[MicrosleepEvent] = []

        # ── Phone usage tracking ───────────────────────────────────────
        self._phone_start: Optional[float] = None
        self._phone_event_count: int = 0

        # ── Distraction (head off-road) tracking ──────────────────────
        self._distraction_start: Optional[float] = None
        self._distraction_event_count: int = 0

        # ── Session management ─────────────────────────────────────────
        self._session_id = uuid.uuid4().hex[:12]
        self._session_start = time.perf_counter()

        # ── No-face handling ──────────────────────────────────────
        self._consecutive_no_face = 0
        self._no_face_threshold = 30   # frames before logging
        self._no_face_reset_threshold = 90  # frames before auto-reset (~6s at 15 FPS)

    def update(
        self,
        eye_closed: bool = False,
        phone_detected: bool = False,
        head_off_road: bool = False,
        face_detected: bool = True,
        face_confidence: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> DriverState:
        """Update driver state with new frame observations.

        Args:
            eye_closed: Whether eyes are classified as closed.
            phone_detected: Whether phone is detected near driver.
            head_off_road: Whether head yaw indicates off-road gaze.
            face_detected: Whether a face was found in the frame.
            face_confidence: Face detection confidence (0-1).
            timestamp: Frame timestamp. Defaults to perf_counter.

        Returns:
            Updated DriverState snapshot.
        """
        ts = timestamp or time.perf_counter()

        # ── Handle no-face scenario ────────────────────────────────
        if not face_detected:
            self._consecutive_no_face += 1
            if self._consecutive_no_face == self._no_face_reset_threshold:
                # Auto-reset: driver likely changed or left seat
                logger.info(
                    f"[StateTracker] No face for {self._consecutive_no_face} frames "
                    f"— auto-resetting session (state drift prevention)"
                )
                self.reset_session()
            elif self._consecutive_no_face > self._no_face_threshold:
                logger.debug("[StateTracker] Extended no-face period")
            return self._build_state(ts, face_detected=False)

        self._consecutive_no_face = 0

        # ── Update PERCLOS ─────────────────────────────────────────────
        self._perclos.update(eye_closed, ts)

        # ── Microsleep detection ───────────────────────────────────────
        eye_closure_duration = 0.0
        if eye_closed:
            if self._eye_closure_start is None:
                self._eye_closure_start = ts
            eye_closure_duration = ts - self._eye_closure_start
        else:
            if self._eye_closure_start is not None:
                duration = ts - self._eye_closure_start
                if duration >= self._microsleep_min_sec:
                    event = MicrosleepEvent(
                        timestamp=ts,
                        duration_sec=round(duration, 2),
                        perclos_at_event=self._perclos.value,
                    )
                    self._microsleep_events.append(event)
                    logger.info(
                        f"[StateTracker] Microsleep detected: "
                        f"{duration:.1f}s (PERCLOS={self._perclos.value:.2f})"
                    )
                self._eye_closure_start = None

        # ── Phone tracking ─────────────────────────────────────────────
        phone_duration = 0.0
        if phone_detected:
            if self._phone_start is None:
                self._phone_start = ts
            phone_duration = ts - self._phone_start
        else:
            if self._phone_start is not None:
                duration = ts - self._phone_start
                if duration >= 1.0:
                    self._phone_event_count += 1
                self._phone_start = None

        # ── Distraction tracking ───────────────────────────────────────
        distraction_duration = 0.0
        if head_off_road:
            if self._distraction_start is None:
                self._distraction_start = ts
            distraction_duration = ts - self._distraction_start
        else:
            if self._distraction_start is not None:
                duration = ts - self._distraction_start
                if duration >= 2.0:
                    self._distraction_event_count += 1
                self._distraction_start = None

        return self._build_state(
            ts,
            face_detected=True,
            face_confidence=face_confidence,
            eye_closed=eye_closed,
            phone_detected=phone_detected,
            head_off_road=head_off_road,
            eye_closure_duration=eye_closure_duration,
            phone_duration=phone_duration,
            distraction_duration=distraction_duration,
        )

    def reset_session(self) -> str:
        """Reset all state for a new driving session.

        Returns:
            New session ID.
        """
        old_id = self._session_id
        self._session_id = uuid.uuid4().hex[:12]
        self._session_start = time.perf_counter()

        self._perclos.reset()
        self._microsleep_events.clear()
        self._eye_closure_start = None
        self._phone_start = None
        self._phone_event_count = 0
        self._distraction_start = None
        self._distraction_event_count = 0
        self._consecutive_no_face = 0

        logger.info(
            f"[StateTracker] Session reset: {old_id} → {self._session_id}"
        )
        return self._session_id

    @property
    def session_summary(self) -> dict:
        """Session-level summary for analytics and GenAI input."""
        return {
            "session_id": self._session_id,
            "duration_sec": round(
                time.perf_counter() - self._session_start, 1
            ),
            "perclos_final": round(self._perclos.value, 4),
            "microsleeps": len(self._microsleep_events),
            "phone_events": self._phone_event_count,
            "distraction_events": self._distraction_event_count,
            "perclos_stats": self._perclos.stats,
        }

    # ── Internal ───────────────────────────────────────────────────────

    def _build_state(
        self,
        timestamp: float,
        face_detected: bool = True,
        face_confidence: float = 0.0,
        eye_closed: bool = False,
        phone_detected: bool = False,
        head_off_road: bool = False,
        eye_closure_duration: float = 0.0,
        phone_duration: float = 0.0,
        distraction_duration: float = 0.0,
    ) -> DriverState:
        """Construct a DriverState snapshot."""
        return DriverState(
            perclos=self._perclos.value,
            eye_closed=eye_closed,
            phone_detected=phone_detected,
            head_off_road=head_off_road,
            microsleep_count=len(self._microsleep_events),
            phone_event_count=self._phone_event_count,
            distraction_event_count=self._distraction_event_count,
            current_eye_closure_sec=eye_closure_duration,
            current_phone_duration_sec=phone_duration,
            current_distraction_duration_sec=distraction_duration,
            session_id=self._session_id,
            session_duration_sec=round(
                timestamp - self._session_start, 1
            ),
            face_detected=face_detected,
            face_confidence=face_confidence,
        )
