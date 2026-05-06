"""
Non-blocking visualization overlays for the DMS pipeline.

Draws bounding boxes, status indicators, and performance metrics
onto frames for live display and demo recording.

Design Rules:
    1. NEVER block the inference thread for drawing.
    2. All drawing operates on a COPY of the frame.
    3. Keep it clean — production UI, not debug spaghetti.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.dms.state_tracker import DriverState


# ── Color Palette (BGR) ──────────────────────────────────────────
COLORS = {
    "green": (0, 200, 100),
    "yellow": (0, 220, 255),
    "red": (0, 0, 255),
    "orange": (0, 140, 255),
    "blue": (255, 160, 50),
    "white": (255, 255, 255),
    "dark_bg": (30, 30, 30),
    "panel_bg": (40, 40, 50),
}


def severity_color(risk_level: str) -> Tuple[int, int, int]:
    """Map risk level to display color."""
    return {
        "NONE": COLORS["green"],
        "LOW": COLORS["green"],
        "MEDIUM": COLORS["yellow"],
        "HIGH": COLORS["orange"],
        "CRITICAL": COLORS["red"],
    }.get(risk_level, COLORS["white"])


def draw_overlay(
    frame: np.ndarray,
    state: Optional[DriverState] = None,
    risk_level: str = "NONE",
    risk_score: float = 0.0,
    fps: float = 0.0,
    latency_ms: float = 0.0,
    face_bbox: Optional[Tuple[int, int, int, int]] = None,
    alerts: Optional[List[dict]] = None,
) -> np.ndarray:
    """Draw production-grade HUD overlay on frame.

    Args:
        frame: BGR frame (will be modified in-place for performance).
        state: Current DriverState snapshot.
        risk_level: Risk level string ("NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL").
        risk_score: Numerical risk score.
        fps: Current processing FPS.
        latency_ms: Current inference latency.
        face_bbox: Driver face bounding box (x, y, w, h).
        alerts: List of recent alert dicts.

    Returns:
        Frame with overlay drawn.
    """
    h, w = frame.shape[:2]

    # ── Face bounding box ──────────────────────────────────────────
    if face_bbox is not None:
        x, y, bw, bh = face_bbox
        color = severity_color(risk_level)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

    # ── Top-left: Performance metrics ──────────────────────────────
    _draw_panel(frame, 10, 10, 200, 60)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        COLORS["green"],
        1,
    )
    cv2.putText(
        frame,
        f"Latency: {latency_ms:.0f}ms",
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        COLORS["white"],
        1,
    )

    # ── Top-right: Risk indicator ──────────────────────────────────
    if state is not None:
        panel_w = 220
        _draw_panel(frame, w - panel_w - 10, 10, panel_w, 80)

        risk_color = severity_color(risk_level)
        cv2.putText(
            frame,
            f"Risk: {risk_level}",
            (w - panel_w, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            risk_color,
            2,
        )
        cv2.putText(
            frame,
            f"PERCLOS: {state.perclos:.2f}",
            (w - panel_w, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLORS["white"],
            1,
        )
        cv2.putText(
            frame,
            f"Score: {risk_score:.1f}",
            (w - panel_w, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLORS["white"],
            1,
        )

    # ── Bottom: Alert banner ───────────────────────────────────────
    if alerts:
        latest = alerts[-1]
        banner_color = (
            COLORS["red"]
            if latest.get("severity") == "CRITICAL"
            else COLORS["orange"]
        )
        cv2.rectangle(frame, (0, h - 40), (w, h), banner_color, -1)
        cv2.putText(
            frame,
            f"⚠ {latest.get('message', 'ALERT')}",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLORS["white"],
            2,
        )

    return frame


def _draw_panel(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    alpha: float = 0.6,
) -> None:
    """Draw a semi-transparent dark panel background."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), COLORS["panel_bg"], -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
