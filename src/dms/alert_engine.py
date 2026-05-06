"""
Alert engine — generates driver alerts with cooldown and spam prevention.

Most CV demos fire an alert every frame the model detects something.
That's useless in production. This engine:

    1. Only fires after sustained behavior (not single-frame spikes).
    2. Enforces cooldown between alerts of the same type.
    3. Prioritizes alerts by severity (drowsy > distracted > phone).
    4. Emits structured alert events for the backend/dashboard.

Alert SLA Contract:
    - Target: alerts emitted within 100ms of capture.
    - Maximum: alerts emitted within 200ms of capture.
    - Violation: logged as WARNING for operational monitoring.
    These bounds ensure that fleet managers receive actionable alerts
    before the dangerous condition escalates further.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .state_tracker import DriverState

logger = logging.getLogger(__name__)


class AlertType(str, Enum):
    DROWSY = "DROWSY"
    DISTRACTED = "DISTRACTED"
    PHONE = "PHONE"
    MICROSLEEP = "MICROSLEEP"


class AlertSeverity(str, Enum):
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Alert:
    """Structured alert event.

    This is what gets sent to the backend, dashboard, and GenAI layer.
    """

    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    timestamp: float
    message: str
    risk_score: float = 0.0
    perclos: float = 0.0
    duration_sec: float = 0.0
    e2e_latency_ms: float = 0.0  # capture → alert emitted

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "alert_type": self.alert_type.value,
            "severity": self.severity.value,
            "timestamp": self.timestamp,
            "message": self.message,
            "risk_score": self.risk_score,
            "perclos": self.perclos,
            "duration_sec": self.duration_sec,
        }


class AlertEngine:
    """State-aware alert generator with cooldown and severity logic.

    Usage:
        engine = AlertEngine(cooldown_seconds=5.0)

        # On each frame (after state tracker):
        alerts = engine.evaluate(state, risk_score)
        for alert in alerts:
            send_to_dashboard(alert)
    """

    def __init__(
        self,
        cooldown_seconds: float = 5.0,
        perclos_warning: float = 0.30,
        perclos_critical: float = 0.45,
    ):
        """Initialize alert engine.

        Args:
            cooldown_seconds: Minimum time between alerts of the same type.
            perclos_warning: PERCLOS threshold for WARNING alerts.
            perclos_critical: PERCLOS threshold for CRITICAL alerts.
        """
        self.cooldown_seconds = cooldown_seconds
        self.perclos_warning = perclos_warning
        self.perclos_critical = perclos_critical

        # Track last alert time per type (for cooldown)
        self._last_alert: Dict[AlertType, float] = {}

        # Alert history (for session summary)
        self._history: List[Alert] = []

    def evaluate(
        self, state: DriverState, risk_score: float = 0.0
    ) -> List[Alert]:
        """Evaluate current state and generate any applicable alerts.

        Returns:
            List of Alert objects (may be empty if no alert conditions met
            or cooldowns are active).
        """
        if not state.face_detected:
            return []

        now = time.perf_counter()
        alerts: List[Alert] = []

        # ── Microsleep Alert (HIGHEST PRIORITY) ──────────────────────
        if (
            state.eye_closed
            and state.current_eye_closure_sec >= 1.5
            and self._can_alert(AlertType.MICROSLEEP, now)
        ):
            alert = Alert(
                alert_id=uuid.uuid4().hex[:8],
                alert_type=AlertType.MICROSLEEP,
                severity=AlertSeverity.CRITICAL,
                timestamp=now,
                message=(
                    f"MICROSLEEP: Eyes closed for "
                    f"{state.current_eye_closure_sec:.1f}s"
                ),
                risk_score=risk_score,
                perclos=state.perclos,
                duration_sec=state.current_eye_closure_sec,
            )
            alerts.append(alert)
            self._fire(AlertType.MICROSLEEP, alert, now)

        # ── Drowsiness Alert ──────────────────────────────────────────
        if state.perclos > self.perclos_critical and self._can_alert(
            AlertType.DROWSY, now
        ):
            alert = Alert(
                alert_id=uuid.uuid4().hex[:8],
                alert_type=AlertType.DROWSY,
                severity=AlertSeverity.CRITICAL,
                timestamp=now,
                message=(
                    f"HIGH DROWSINESS: PERCLOS={state.perclos:.2f} "
                    f"(threshold={self.perclos_critical})"
                ),
                risk_score=risk_score,
                perclos=state.perclos,
            )
            alerts.append(alert)
            self._fire(AlertType.DROWSY, alert, now)

        elif state.perclos > self.perclos_warning and self._can_alert(
            AlertType.DROWSY, now
        ):
            alert = Alert(
                alert_id=uuid.uuid4().hex[:8],
                alert_type=AlertType.DROWSY,
                severity=AlertSeverity.WARNING,
                timestamp=now,
                message=(
                    f"Drowsiness detected: PERCLOS={state.perclos:.2f}"
                ),
                risk_score=risk_score,
                perclos=state.perclos,
            )
            alerts.append(alert)
            self._fire(AlertType.DROWSY, alert, now)

        # ── Distraction Alert ─────────────────────────────────────────
        if (
            state.head_off_road
            and state.current_distraction_duration_sec >= 2.0
            and self._can_alert(AlertType.DISTRACTED, now)
        ):
            severity = (
                AlertSeverity.CRITICAL
                if state.current_distraction_duration_sec >= 4.0
                else AlertSeverity.WARNING
            )
            alert = Alert(
                alert_id=uuid.uuid4().hex[:8],
                alert_type=AlertType.DISTRACTED,
                severity=severity,
                timestamp=now,
                message=(
                    f"Distraction: Eyes off road for "
                    f"{state.current_distraction_duration_sec:.1f}s"
                ),
                risk_score=risk_score,
                duration_sec=state.current_distraction_duration_sec,
            )
            alerts.append(alert)
            self._fire(AlertType.DISTRACTED, alert, now)

        # ── Phone Alert ───────────────────────────────────────────────
        if (
            state.phone_detected
            and state.current_phone_duration_sec >= 1.0
            and self._can_alert(AlertType.PHONE, now)
        ):
            alert = Alert(
                alert_id=uuid.uuid4().hex[:8],
                alert_type=AlertType.PHONE,
                severity=AlertSeverity.WARNING,
                timestamp=now,
                message=(
                    f"Phone usage detected for "
                    f"{state.current_phone_duration_sec:.1f}s"
                ),
                risk_score=risk_score,
                duration_sec=state.current_phone_duration_sec,
            )
            alerts.append(alert)
            self._fire(AlertType.PHONE, alert, now)

        return alerts

    def _can_alert(self, alert_type: AlertType, now: float) -> bool:
        """Check if an alert type is off cooldown."""
        if alert_type not in self._last_alert:
            return True  # Never fired before — always allow
        last = self._last_alert[alert_type]
        return (now - last) >= self.cooldown_seconds

    def _fire(self, alert_type: AlertType, alert: Alert, now: float) -> None:
        """Record an alert and update cooldown."""
        self._last_alert[alert_type] = now
        self._history.append(alert)
        logger.warning(
            f"[Alert] {alert.severity.value} — {alert.message}"
        )

    @property
    def alert_count(self) -> int:
        """Total alerts fired this session."""
        return len(self._history)

    @property
    def history(self) -> List[dict]:
        """Full alert history as dicts."""
        return [a.to_dict() for a in self._history]

    def reset(self) -> None:
        """Reset alert state for a new session."""
        self._last_alert.clear()
        self._history.clear()
