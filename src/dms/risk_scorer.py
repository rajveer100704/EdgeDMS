"""
Risk scorer — computes a weighted risk score from driver state.

This is a simple but effective approach for V1:
    - Each behavioral signal contributes to a cumulative risk score.
    - Weights are configurable (drowsiness > distraction > phone).
    - The score drives alert priority and GenAI summary severity.

Future Enhancement:
    - Replace with a learned risk model trained on incident data.
    - Add temporal decay (recent events matter more than old ones).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .state_tracker import DriverState


@dataclass
class RiskWeights:
    """Configurable weights for risk score computation."""

    drowsy: float = 2.0
    distracted: float = 1.5
    phone: float = 1.0
    microsleep: float = 2.5  # microsleeps are very dangerous


class RiskScorer:
    """Computes a composite risk score from DriverState.

    Risk score is a weighted sum of behavioral signals, normalized
    to a 0-10 scale for human readability.

    Usage:
        scorer = RiskScorer()
        score = scorer.compute(driver_state)
        level = scorer.risk_level(driver_state)  # "LOW" / "MEDIUM" / "HIGH"
    """

    def __init__(self, weights: RiskWeights | None = None):
        self.weights = weights or RiskWeights()

    def compute(self, state: DriverState) -> float:
        """Compute risk score from current driver state.

        Args:
            state: Current DriverState snapshot.

        Returns:
            Risk score (0.0 to ~10.0, uncapped).
        """
        if not state.face_detected:
            return 0.0  # Can't assess risk without a face

        score = 0.0

        # ── Drowsiness component ──────────────────────────────────────
        if state.perclos > 0.40:
            score += self.weights.drowsy * (state.perclos / 0.40)
        elif state.perclos > 0.25:
            # Moderate drowsiness — partial score
            score += self.weights.drowsy * 0.5

        # ── Microsleep component ──────────────────────────────────────
        if state.microsleep_count > 0:
            # Each microsleep adds significant risk, with diminishing returns
            score += self.weights.microsleep * min(state.microsleep_count, 5)

        # ── Distraction component ─────────────────────────────────────
        if state.head_off_road:
            duration_factor = min(state.current_distraction_duration_sec / 3.0, 1.0)
            score += self.weights.distracted * duration_factor

        if state.distraction_event_count > 0:
            score += self.weights.distracted * 0.3 * min(
                state.distraction_event_count, 5
            )

        # ── Phone component ───────────────────────────────────────────
        if state.phone_detected:
            duration_factor = min(state.current_phone_duration_sec / 2.0, 1.0)
            score += self.weights.phone * duration_factor

        if state.phone_event_count > 0:
            score += self.weights.phone * 0.3 * min(
                state.phone_event_count, 5
            )

        return round(score, 2)

    def risk_level(self, state: DriverState) -> str:
        """Categorize risk into human-readable levels.

        Returns:
            "NONE", "LOW", "MEDIUM", "HIGH", or "CRITICAL"
        """
        score = self.compute(state)

        if score < 1.0:
            return "NONE"
        elif score < 2.5:
            return "LOW"
        elif score < 5.0:
            return "MEDIUM"
        elif score < 7.5:
            return "HIGH"
        else:
            return "CRITICAL"

    def breakdown(self, state: DriverState) -> Dict[str, float]:
        """Detailed risk score breakdown by component.

        Useful for dashboards and debugging.
        """
        return {
            "total": self.compute(state),
            "level": self.risk_level(state),
            "perclos": round(state.perclos, 4),
            "microsleeps": state.microsleep_count,
            "phone_events": state.phone_event_count,
            "distraction_events": state.distraction_event_count,
        }
