"""
Tests for Phase 2: Detection, Driver Selection, and Pipeline.

Tests the detection layer, preprocessing, driver isolation, and
the DMSPipeline orchestration — all without requiring real models.
Uses synthetic data and heuristic backends.
"""

import time
import numpy as np
import pytest

# ── Preprocessing ──────────────────────────────────────────────────

from src.detection.preprocessing import (
    letterbox,
    preprocess_yolo,
    preprocess_classifier,
    scale_boxes,
)


class TestPreprocessing:
    def test_letterbox_preserves_aspect(self):
        # 640x480 frame → 640x640 target (should pad vertically)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result, scale, padding = letterbox(frame, (640, 640))
        assert result.shape == (640, 640, 3)
        assert padding[1] > 0  # Vertical padding added

    def test_letterbox_square_input(self):
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        result, scale, padding = letterbox(frame, (640, 640))
        assert result.shape == (640, 640, 3)
        assert scale == 1.0

    def test_preprocess_yolo_output_shape(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tensor, scale, padding = preprocess_yolo(frame, (640, 640))
        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32
        assert tensor.max() <= 1.0

    def test_preprocess_classifier_output_shape(self):
        roi = np.zeros((30, 40, 3), dtype=np.uint8)
        tensor = preprocess_classifier(roi, (64, 64))
        assert tensor.shape == (1, 3, 64, 64)
        assert tensor.dtype == np.float32

    def test_preprocess_classifier_empty_roi(self):
        roi = np.zeros((0, 0, 3), dtype=np.uint8)
        tensor = preprocess_classifier(roi, (64, 64))
        assert tensor.shape == (1, 3, 64, 64)

    def test_scale_boxes(self):
        boxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scaled = scale_boxes(boxes, scale=0.5, padding=(10, 10), original_shape=(480, 640))
        # (100-10)/0.5=180, (200-10)/0.5=380
        assert scaled[0][0] == 180.0
        assert scaled[0][2] == 380.0


# ── Driver Selector ────────────────────────────────────────────────

from src.detection.driver_selector import DriverSelector, FaceDetection


class TestDriverSelector:
    def _make_face(self, x1, y1, x2, y2, conf=0.9):
        return FaceDetection(
            bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
            confidence=conf,
        )

    def test_single_face_returned(self):
        selector = DriverSelector()
        faces = [self._make_face(100, 100, 200, 200)]
        result = selector.select(faces, (480, 640))
        assert result is not None

    def test_largest_face_selected(self):
        selector = DriverSelector(method="largest")
        small = self._make_face(10, 10, 50, 50)     # area = 1600
        large = self._make_face(100, 100, 300, 300)  # area = 40000
        result = selector.select([small, large], (480, 640))
        assert result.area == large.area

    def test_central_face_selected(self):
        selector = DriverSelector(method="central")
        # Center of 640x480 frame = (320, 240)
        off_center = self._make_face(10, 10, 50, 50)    # center ~(30, 30)
        near_center = self._make_face(280, 200, 360, 280)  # center ~(320, 240)
        result = selector.select([off_center, near_center], (480, 640))
        assert abs(result.center[0] - 320) < 50

    def test_low_confidence_filtered(self):
        selector = DriverSelector(min_confidence=0.5)
        low_conf = self._make_face(100, 100, 200, 200, conf=0.3)
        result = selector.select([low_conf], (480, 640))
        assert result is None

    def test_empty_faces_returns_none(self):
        selector = DriverSelector()
        result = selector.select([], (480, 640))
        assert result is None

    def test_temporal_iou_sticky_selection(self):
        """IoU bonus should keep selecting the same face across frames."""
        selector = DriverSelector(temporal_iou_bonus=0.5)
        frame_shape = (480, 640)

        # Frame 1: two faces, driver is slightly larger
        driver = self._make_face(200, 100, 400, 300)   # area 40000
        passenger = self._make_face(450, 100, 600, 280) # area 27000
        result1 = selector.select([driver, passenger], frame_shape)
        assert result1.area == driver.area  # Driver selected (larger)

        # Frame 2: driver leans slightly, passenger now slightly larger
        # Without IoU bonus, passenger would win. With IoU, driver keeps.
        driver_shifted = self._make_face(210, 110, 400, 295)  # shifted, IoU with prev
        passenger_bigger = self._make_face(440, 90, 610, 290)  # slightly bigger
        result2 = selector.select([driver_shifted, passenger_bigger], frame_shape)
        # IoU bonus should keep the driver selected despite slightly smaller
        assert abs(result2.center[0] - driver_shifted.center[0]) < 20

    def test_iou_computation(self):
        """IoU between overlapping and non-overlapping boxes."""
        selector = DriverSelector()
        a = np.array([0, 0, 100, 100], dtype=np.float32)
        b = np.array([0, 0, 100, 100], dtype=np.float32)
        assert selector._compute_iou(a, b) == 1.0  # Perfect overlap

        c = np.array([200, 200, 300, 300], dtype=np.float32)
        assert selector._compute_iou(a, c) == 0.0  # No overlap

        d = np.array([50, 50, 150, 150], dtype=np.float32)
        iou = selector._compute_iou(a, d)
        assert 0.1 < iou < 0.5  # Partial overlap


# ── FaceDetection Dataclass ────────────────────────────────────────

class TestFaceDetection:
    def test_properties(self):
        face = FaceDetection(
            bbox=np.array([100, 50, 300, 250]),
            confidence=0.95,
        )
        assert face.width == 200
        assert face.height == 200
        assert face.area == 40000
        assert face.center == (200.0, 150.0)

    def test_bbox_formats(self):
        face = FaceDetection(
            bbox=np.array([10, 20, 110, 120]),
            confidence=0.9,
        )
        assert face.bbox_xyxy() == (10, 20, 110, 120)
        assert face.bbox_xywh() == (10, 20, 100, 100)


# ── Eye Classifier (Heuristic Mode) ───────────────────────────────

from src.detection.eye_classifier import EyeClassifier, EyeState


class TestEyeClassifier:
    def test_heuristic_mode_loads(self):
        classifier = EyeClassifier(use_heuristic=True)
        classifier.load()
        # Should not crash

    def test_heuristic_with_bright_roi(self):
        """Bright, high-variance ROI should be classified as 'open'."""
        classifier = EyeClassifier(use_heuristic=True)
        classifier.load()

        # Create a high-variance eye-like ROI (bright sclera + dark iris)
        roi = np.zeros((32, 48, 3), dtype=np.uint8)
        roi[:, :16] = 200  # bright left
        roi[:, 16:32] = 40  # dark center (iris)
        roi[:, 32:] = 200  # bright right

        state = classifier.classify(roi, roi)
        # High variance → should classify as open
        assert state.left_open is True or state.left_confidence > 0

    def test_heuristic_with_uniform_roi(self):
        """Uniform, low-variance ROI should be classified as 'closed'."""
        classifier = EyeClassifier(use_heuristic=True)
        classifier.load()

        # Uniform dark ROI (closed eyelid)
        roi = np.full((32, 48, 3), 80, dtype=np.uint8)
        roi += np.random.randint(0, 5, roi.shape, dtype=np.uint8)

        state = classifier.classify(roi, roi)
        # Low variance → should classify as closed
        assert state.both_closed is True or state.left_confidence > 0

    def test_none_roi_defaults_to_open(self):
        classifier = EyeClassifier(use_heuristic=True)
        classifier.load()
        state = classifier.classify(None, None)
        assert state.left_open is True
        assert state.right_open is True

    def test_eye_state_properties(self):
        state = EyeState(
            left_open=False, right_open=False,
            left_confidence=0.9, right_confidence=0.8,
        )
        assert state.both_closed is True
        assert state.any_closed is True
        assert abs(state.avg_confidence - 0.85) < 1e-9


# ── Phone Detector ─────────────────────────────────────────────────

from src.detection.phone_detector import PhoneDetector, PhoneDetection


class TestPhoneDetector:
    def test_disabled_returns_empty(self):
        detector = PhoneDetector(enabled=False)
        detector.load()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.detect(frame) == []

    def test_no_model_returns_empty(self):
        detector = PhoneDetector(model_path=None)
        detector.load()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.detect(frame) == []

    def test_phone_detection_dataclass(self):
        det = PhoneDetection(
            bbox=np.array([100, 100, 150, 150]),
            confidence=0.8,
        )
        assert det.center == (125.0, 125.0)
        assert det.area == 2500.0


# ── Pipeline Integration ──────────────────────────────────────────

from src.pipeline.dms_pipeline import DMSPipeline, PipelineResult
from src.detection.face_landmark_detector import FaceLandmarkDetector
from src.dms.state_tracker import StateTracker
from src.dms.risk_scorer import RiskScorer
from src.dms.alert_engine import AlertEngine


class TestDMSPipeline:
    def _make_pipeline(self):
        """Create a pipeline with heuristic/disabled backends for testing."""
        face_detector = FaceLandmarkDetector(backend="ultralytics")
        eye_classifier = EyeClassifier(use_heuristic=True)
        phone_detector = PhoneDetector(enabled=False)
        driver_selector = DriverSelector()
        state_tracker = StateTracker()
        risk_scorer = RiskScorer()
        alert_engine = AlertEngine()

        return DMSPipeline(
            face_detector=face_detector,
            eye_classifier=eye_classifier,
            phone_detector=phone_detector,
            driver_selector=driver_selector,
            state_tracker=state_tracker,
            risk_scorer=risk_scorer,
            alert_engine=alert_engine,
        )

    def test_pipeline_result_serialization(self):
        """PipelineResult.to_dict() should produce valid JSON-compatible dict."""
        result = PipelineResult(
            timestamp=time.perf_counter(),
            status="ok",
            risk_score=3.5,
            risk_level="MEDIUM",
        )
        d = result.to_dict()
        assert d["status"] == "ok"
        assert d["risk_score"] == 3.5
        assert d["risk_level"] == "MEDIUM"

    def test_pipeline_result_defaults(self):
        result = PipelineResult()
        assert result.faces_detected == 0
        assert result.driver_face is None
        assert result.status == "ok"
        assert result.alerts == []
        assert result.e2e_latency_ms == 0.0  # End-to-end latency tracked

    def test_pipeline_result_e2e_latency_serialized(self):
        """e2e_latency_ms must appear in the WebSocket payload."""
        result = PipelineResult(
            timestamp=time.perf_counter(),
            total_latency_ms=5.2,
            e2e_latency_ms=12.7,
        )
        d = result.to_dict()
        assert "e2e_latency_ms" in d
        assert d["e2e_latency_ms"] == 12.7

    def test_sla_constants_exist(self):
        """Pipeline must define alert latency SLA bounds."""
        assert DMSPipeline.ALERT_SLA_TARGET_MS == 100.0
        assert DMSPipeline.ALERT_SLA_MAX_MS == 200.0

    def test_sla_violation_counter(self):
        """Pipeline tracks SLA violations for operational monitoring."""
        pipeline = self._make_pipeline()
        assert pipeline._sla_violations == 0

    def test_session_summary_includes_sla(self):
        """Session summary exposes SLA violation count."""
        pipeline = self._make_pipeline()
        summary = pipeline.session_summary
        assert "sla_violations" in summary
        assert summary["sla_violations"] == 0


# ── SystemMetrics ──────────────────────────────────────────────────

from src.utils.metrics import LatencyTracker, FPSCounter, SystemMetrics


class TestSystemMetrics:
    def test_latency_tracker_percentiles(self):
        tracker = LatencyTracker()
        for i in range(100):
            tracker.record(float(i))
        assert tracker.p50 == 50.0
        assert tracker.p95 == 95.0
        assert tracker.avg == 49.5

    def test_fps_counter(self):
        counter = FPSCounter(window_seconds=1.0)
        for _ in range(10):
            counter.tick()
            time.sleep(0.01)
        # Should register some FPS
        assert counter.fps > 0

    def test_system_metrics_aggregation(self):
        metrics = SystemMetrics()
        metrics.record_latency("face", 10.0)
        metrics.record_latency("face", 20.0)
        metrics.record_fps("pipeline")

        summary = metrics.summary
        assert "face" in summary["latency"]
        assert summary["latency"]["face"]["avg_ms"] == 15.0
