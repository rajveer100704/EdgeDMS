"""
DMS Pipeline — the main orchestration layer.

This is where everything connects:
    frame → face detection → driver isolation → eye classification →
    phone detection → state tracking → risk scoring → alerts

Design Principles:
    1. Pipeline.process() is stateless per-frame, except for StateTracker.
    2. Every model failure is handled gracefully — one bad component
       doesn't crash the entire pipeline.
    3. Processing order is dependency-ordered:
       face → (eye, phone, head_pose) → state → risk → alert
    4. Latency of each stage is tracked independently.

This is the function passed to InferenceWorker as process_fn.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.detection.driver_selector import DriverSelector, FaceDetection
from src.detection.eye_classifier import EyeClassifier, EyeState
from src.detection.face_landmark_detector import FaceLandmarkDetector
from src.detection.phone_detector import PhoneDetector
from src.dms.alert_engine import Alert, AlertEngine
from src.dms.risk_scorer import RiskScorer
from src.dms.state_tracker import DriverState, StateTracker
from src.utils.metrics import SystemMetrics

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete result from a single frame processing cycle.

    Carries everything the UI, backend, and GenAI layers need.
    """

    # Detection results
    faces_detected: int = 0
    driver_face: Optional[FaceDetection] = None
    eye_state: Optional[EyeState] = None
    phone_near_driver: bool = False

    # Intelligence results
    driver_state: Optional[DriverState] = None
    risk_score: float = 0.0
    risk_level: str = "NONE"
    alerts: List[Alert] = field(default_factory=list)

    # Diagnostics
    timestamp: float = 0.0
    total_latency_ms: float = 0.0
    e2e_latency_ms: float = 0.0  # capture → alert emitted (full reaction time)
    stage_latencies: Dict[str, float] = field(default_factory=dict)
    status: str = "ok"

    def to_dict(self) -> dict:
        """Serialize for WebSocket / API transmission."""
        return {
            "timestamp": self.timestamp,
            "status": self.status,
            "faces_detected": self.faces_detected,
            "has_driver": self.driver_face is not None,
            "eye_state": {
                "left_open": self.eye_state.left_open,
                "right_open": self.eye_state.right_open,
                "both_closed": self.eye_state.both_closed,
            } if self.eye_state else None,
            "phone_detected": self.phone_near_driver,
            "driver_state": {
                "perclos": round(self.driver_state.perclos, 4),
                "microsleep_count": self.driver_state.microsleep_count,
                "phone_event_count": self.driver_state.phone_event_count,
                "session_id": self.driver_state.session_id,
            } if self.driver_state else None,
            "risk_score": round(self.risk_score, 2),
            "risk_level": self.risk_level,
            "alerts": [a.to_dict() for a in self.alerts],
            "latency_ms": round(self.total_latency_ms, 1),
            "e2e_latency_ms": round(self.e2e_latency_ms, 1),
        }


class DMSPipeline:
    """Main DMS processing pipeline.

    Orchestrates all detection, state tracking, and alerting components
    into a single process(frame, timestamp) call.

    Usage:
        pipeline = DMSPipeline.from_config(config)
        pipeline.initialize()

        # Called by InferenceWorker on each frame:
        result = pipeline.process(frame, timestamp)
    """

    # Alert SLA contract: bounds on capture-to-alert latency
    ALERT_SLA_TARGET_MS = 100.0   # target: 100ms
    ALERT_SLA_MAX_MS = 200.0      # hard max: 200ms

    def __init__(
        self,
        face_detector: FaceLandmarkDetector,
        eye_classifier: EyeClassifier,
        phone_detector: PhoneDetector,
        driver_selector: DriverSelector,
        state_tracker: StateTracker,
        risk_scorer: RiskScorer,
        alert_engine: AlertEngine,
        metrics: Optional[SystemMetrics] = None,
    ):
        self.face_detector = face_detector
        self.eye_classifier = eye_classifier
        self.phone_detector = phone_detector
        self.driver_selector = driver_selector
        self.state_tracker = state_tracker
        self.risk_scorer = risk_scorer
        self.alert_engine = alert_engine
        self.metrics = metrics or SystemMetrics()
        self.frame_buffer: Optional["FrameBuffer"] = None  # set by StreamManager

        self._initialized = False
        self._frame_count = 0
        self._sla_violations = 0

    @classmethod
    def from_config(cls, config) -> "DMSPipeline":
        """Build pipeline from DMSConfig.

        This is the recommended way to create a pipeline. It reads
        model paths, thresholds, and backend preferences from config.
        """
        # ── Face detector ──────────────────────────────────────────
        face_cfg = config.get("models", "face", default={})
        face_detector = FaceLandmarkDetector(
            model_path=face_cfg.get("path", "models/yolov8n-face.pt"),
            backend=face_cfg.get("backend_type", "ultralytics"),
            input_size=tuple(face_cfg.get("input_size", [1, 3, 640, 640])[2:]),
            conf_threshold=0.5,
            device=face_cfg.get("device", "cpu"),
        )

        # ── Eye classifier ─────────────────────────────────────────
        eye_cfg = config.get("models", "eye", default={})
        eye_model_path = eye_cfg.get("path", None)
        eye_classifier = EyeClassifier(
            model_path=eye_model_path,
            input_size=(64, 64),
            device=eye_cfg.get("device", "cpu"),
            use_heuristic=eye_model_path is None,
        )

        # ── Phone detector ─────────────────────────────────────────
        phone_cfg = config.get("models", "phone", default={})
        phone_model_path = phone_cfg.get("path", None)
        phone_detector = PhoneDetector(
            model_path=phone_model_path,
            backend=phone_cfg.get("backend_type", "ultralytics"),
            device=phone_cfg.get("device", "cpu"),
            enabled=phone_model_path is not None,
        )

        # ── Driver selector ────────────────────────────────────────
        ds_cfg = config.get("driver_selection", default={})
        driver_selector = DriverSelector(
            method=ds_cfg.get("method", "largest_central"),
            center_weight=ds_cfg.get("center_weight", 0.5),
        )

        # ── DMS intelligence ───────────────────────────────────────
        perclos_cfg = config.get("dms", "perclos", default={})
        state_tracker = StateTracker(
            perclos_window=perclos_cfg.get("window_seconds", 30),
            perclos_threshold=perclos_cfg.get("threshold", 0.40),
            ema_alpha=perclos_cfg.get("ema_alpha", 0.2),
            microsleep_min_sec=config.get(
                "dms", "microsleep", "min_duration_sec", default=1.5
            ),
        )

        alert_cfg = config.get("alerts", default={})
        risk_scorer = RiskScorer()
        alert_engine = AlertEngine(
            cooldown_seconds=alert_cfg.get("cooldown_seconds", 5.0),
        )

        return cls(
            face_detector=face_detector,
            eye_classifier=eye_classifier,
            phone_detector=phone_detector,
            driver_selector=driver_selector,
            state_tracker=state_tracker,
            risk_scorer=risk_scorer,
            alert_engine=alert_engine,
        )

    def initialize(self) -> None:
        """Load all models. Call once before processing begins."""
        logger.info("[Pipeline] Initializing all detectors...")

        self.face_detector.load()
        self.eye_classifier.load()
        self.phone_detector.load()

        self._initialized = True
        logger.info("[Pipeline] All detectors loaded. Ready to process.")

    def process(self, frame: np.ndarray, timestamp: float) -> PipelineResult:
        """Process a single frame through the full DMS pipeline.

        This is the function passed to InferenceWorker.

        Args:
            frame: BGR frame from camera.
            timestamp: Frame capture timestamp.

        Returns:
            PipelineResult with all detection and intelligence data.
        """
        pipeline_start = time.perf_counter()
        result = PipelineResult(timestamp=timestamp)
        stage_times: Dict[str, float] = {}

        try:
            # ── Stage 1: Face Detection ────────────────────────────
            t0 = time.perf_counter()
            faces = self.face_detector.detect(frame)
            stage_times["face_detect"] = (time.perf_counter() - t0) * 1000

            result.faces_detected = len(faces)

            if not faces:
                # No face — update state tracker with no-face signal
                result.driver_state = self.state_tracker.update(
                    face_detected=False, timestamp=timestamp
                )
                result.status = "no_face"
                result.total_latency_ms = (
                    time.perf_counter() - pipeline_start
                ) * 1000
                result.stage_latencies = stage_times
                self._record_metrics(result)
                return result

            # ── Stage 2: Driver Isolation ──────────────────────────
            t0 = time.perf_counter()
            driver_face = self.driver_selector.select(
                faces, frame.shape[:2]
            )
            stage_times["driver_select"] = (time.perf_counter() - t0) * 1000
            result.driver_face = driver_face

            if driver_face is None:
                result.driver_state = self.state_tracker.update(
                    face_detected=False, timestamp=timestamp
                )
                result.status = "no_driver"
                result.total_latency_ms = (
                    time.perf_counter() - pipeline_start
                ) * 1000
                result.stage_latencies = stage_times
                self._record_metrics(result)
                return result

            # ── Stage 3: Eye Classification ────────────────────────
            t0 = time.perf_counter()
            left_roi, right_roi = self.face_detector.extract_eye_rois(
                frame, driver_face
            )
            eye_state = self.eye_classifier.classify(left_roi, right_roi)
            stage_times["eye_classify"] = (time.perf_counter() - t0) * 1000
            result.eye_state = eye_state

            # ── Stage 4: Phone Detection ───────────────────────────
            t0 = time.perf_counter()
            phone_near = self.phone_detector.detect_near_driver(
                frame, driver_face
            )
            stage_times["phone_detect"] = (time.perf_counter() - t0) * 1000
            result.phone_near_driver = phone_near

            # ── Stage 5: State Update ──────────────────────────────
            t0 = time.perf_counter()
            driver_state = self.state_tracker.update(
                eye_closed=eye_state.both_closed,
                phone_detected=phone_near,
                head_off_road=False,  # TODO: add head pose estimation
                face_detected=True,
                face_confidence=driver_face.confidence,
                timestamp=timestamp,
            )
            stage_times["state_update"] = (time.perf_counter() - t0) * 1000
            result.driver_state = driver_state

            # ── Stage 6: Risk Scoring ──────────────────────────────
            risk_score = self.risk_scorer.compute(driver_state)
            risk_level = self.risk_scorer.risk_level(driver_state)
            result.risk_score = risk_score
            result.risk_level = risk_level

            # ── Stage 7: Alert Generation ──────────────────────────
            alerts = self.alert_engine.evaluate(driver_state, risk_score)
            result.alerts = alerts

            result.status = "ok"

        except Exception as e:
            logger.error(f"[Pipeline] Processing error: {e}", exc_info=True)
            result.status = f"error: {str(e)}"

        # ── Finalize ───────────────────────────────────────────
        now = time.perf_counter()
        result.total_latency_ms = (now - pipeline_start) * 1000
        result.e2e_latency_ms = (now - timestamp) * 1000  # capture → done
        result.stage_latencies = stage_times
        self._frame_count += 1
        self._record_metrics(result)

        return result

    def _record_metrics(self, result: PipelineResult) -> None:
        """Record frame metrics for dashboard/monitoring."""
        self.metrics.record_latency("pipeline_total", result.total_latency_ms)
        self.metrics.record_latency("e2e_capture_to_alert", result.e2e_latency_ms)
        self.metrics.record_fps("pipeline")

        for stage, latency in result.stage_latencies.items():
            self.metrics.record_latency(stage, latency)

        # SLA validation: warn on latency bound violations
        if result.e2e_latency_ms > self.ALERT_SLA_MAX_MS:
            self._sla_violations += 1
            logger.warning(
                f"[Pipeline] Alert SLA VIOLATION: e2e={result.e2e_latency_ms:.1f}ms "
                f"> {self.ALERT_SLA_MAX_MS}ms max (violations={self._sla_violations})"
            )

        # Backpressure: record frame drop rate if buffer is attached
        if self.frame_buffer is not None:
            self.metrics.record_latency(
                "frame_drop_rate",
                self.frame_buffer.drop_rate * 100,  # as percentage
            )

    @property
    def session_summary(self) -> dict:
        """Get session summary for GenAI / analytics."""
        summary = {
            "frames_processed": self._frame_count,
            "sla_violations": self._sla_violations,
            "state_tracker": self.state_tracker.session_summary,
            "alerts": self.alert_engine.history,
            "metrics": self.metrics.summary,
        }
        if self.frame_buffer is not None:
            summary["backpressure"] = self.frame_buffer.stats
        return summary
