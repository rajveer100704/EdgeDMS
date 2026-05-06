"""
Tests for the DMS core infrastructure.

Validates:
    1. Inference types and contracts
    2. PERCLOS temporal logic
    3. StateTracker behavior
    4. RiskScorer correctness
    5. AlertEngine cooldowns
    6. FrameBuffer thread safety
"""

import time
import threading

import numpy as np
import pytest

# ── Inference Types ────────────────────────────────────────────────

from src.inference.types import InferenceInput, InferenceOutput, InferenceTimer


class TestInferenceTypes:
    def test_input_requires_ndarray(self):
        """InferenceInput must reject non-numpy tensor."""
        with pytest.raises(TypeError):
            InferenceInput(tensor=[1, 2, 3])

    def test_input_accepts_ndarray(self):
        inp = InferenceInput(
            tensor=np.zeros((1, 3, 640, 640), dtype=np.float32),
            metadata={"camera_id": "front"},
        )
        assert inp.tensor.shape == (1, 3, 640, 640)
        assert inp.metadata["camera_id"] == "front"

    def test_input_is_frozen(self):
        """InferenceInput should be immutable."""
        inp = InferenceInput(tensor=np.zeros((1,)))
        with pytest.raises(AttributeError):
            inp.tensor = np.ones((1,))

    def test_output_primary_accessor(self):
        out = InferenceOutput(
            raw_outputs=[np.array([1, 2, 3])],
            latency_ms=5.0,
            backend_name="test",
        )
        np.testing.assert_array_equal(out.primary_output, [1, 2, 3])

    def test_output_empty_raises(self):
        out = InferenceOutput(
            raw_outputs=[],
            latency_ms=0.0,
            backend_name="test",
            success=False,
            error="failed",
        )
        with pytest.raises(ValueError):
            _ = out.primary_output

    def test_timer_measures_latency(self):
        with InferenceTimer() as timer:
            time.sleep(0.01)
        assert timer.elapsed_ms >= 5  # At least 5ms (generous for CI)


# ── PERCLOS ────────────────────────────────────────────────────────

from src.dms.perclos import PERCLOS, EMASmoother


class TestEMASmoother:
    def test_first_value_is_raw(self):
        s = EMASmoother(alpha=0.3)
        assert s.update(1.0) == 1.0

    def test_smoothing(self):
        s = EMASmoother(alpha=0.3)
        s.update(0.0)
        val = s.update(1.0)
        # 0.3 * 1.0 + 0.7 * 0.0 = 0.3
        assert abs(val - 0.3) < 1e-6

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            EMASmoother(alpha=0.0)
        with pytest.raises(ValueError):
            EMASmoother(alpha=1.5)


class TestPERCLOS:
    def test_all_closed(self):
        p = PERCLOS(window_seconds=5, ema_alpha=1.0)  # alpha=1 = no smoothing
        for i in range(100):
            p.update(eye_closed=True, timestamp=i * 0.05)
        assert p.value > 0.9

    def test_all_open(self):
        p = PERCLOS(window_seconds=5, ema_alpha=1.0)
        for i in range(100):
            p.update(eye_closed=False, timestamp=i * 0.05)
        assert p.value < 0.01

    def test_half_closed(self):
        p = PERCLOS(window_seconds=5, ema_alpha=1.0)
        for i in range(100):
            p.update(eye_closed=(i % 2 == 0), timestamp=i * 0.05)
        assert 0.4 < p.value < 0.6

    def test_window_expiry(self):
        """Old entries should be pruned."""
        p = PERCLOS(window_seconds=2, ema_alpha=1.0)
        # First 2 seconds: all closed
        for i in range(40):
            p.update(eye_closed=True, timestamp=i * 0.05)
        # Next 2 seconds: all open
        for i in range(40, 80):
            p.update(eye_closed=False, timestamp=i * 0.05)
        # After window, only open entries remain
        assert p.value < 0.1

    def test_drowsiness_threshold(self):
        p = PERCLOS(window_seconds=5, threshold=0.40, ema_alpha=1.0)
        # 50% closure → above 0.40 threshold
        for i in range(100):
            p.update(eye_closed=(i % 2 == 0), timestamp=i * 0.05)
        assert p.is_drowsy

    def test_reset(self):
        p = PERCLOS()
        p.update(True, 1.0)
        p.reset()
        assert p.value == 0.0
        assert p.raw_value == 0.0


# ── StateTracker ───────────────────────────────────────────────────

from src.dms.state_tracker import StateTracker


class TestStateTracker:
    def test_basic_update(self):
        tracker = StateTracker()
        state = tracker.update(
            eye_closed=False,
            phone_detected=False,
            head_off_road=False,
            face_detected=True,
            face_confidence=0.95,
            timestamp=1.0,
        )
        assert state.face_detected is True
        assert state.perclos == 0.0

    def test_microsleep_detection(self):
        tracker = StateTracker(microsleep_min_sec=1.0)
        base = time.perf_counter()
        # Eyes closed for 2 seconds
        for i in range(30):
            tracker.update(eye_closed=True, timestamp=base + i * 0.1)
        # Eyes open — triggers microsleep count
        state = tracker.update(eye_closed=False, timestamp=base + 3.0)
        assert state.microsleep_count >= 1

    def test_phone_event_counting(self):
        tracker = StateTracker()
        base = time.perf_counter()
        # Phone for 2 seconds
        for i in range(20):
            tracker.update(phone_detected=True, timestamp=base + i * 0.1)
        # Phone stops
        state = tracker.update(phone_detected=False, timestamp=base + 2.0)
        assert state.phone_event_count >= 1

    def test_no_face_handling(self):
        tracker = StateTracker()
        state = tracker.update(face_detected=False, timestamp=1.0)
        assert state.face_detected is False

    def test_session_reset(self):
        tracker = StateTracker()
        old_session = tracker._session_id
        new_id = tracker.reset_session()
        assert new_id != old_session

    def test_auto_reset_on_prolonged_no_face(self):
        """Session auto-resets after 90 consecutive no-face frames (state drift prevention)."""
        tracker = StateTracker()
        old_session = tracker._session_id
        base = time.perf_counter()

        # Simulate 89 no-face frames — should NOT reset
        for i in range(89):
            tracker.update(face_detected=False, timestamp=base + i * 0.066)
        assert tracker._session_id == old_session

        # Frame 90 — should trigger auto-reset
        tracker.update(face_detected=False, timestamp=base + 90 * 0.066)
        assert tracker._session_id != old_session  # New session started


# ── RiskScorer ─────────────────────────────────────────────────────

from src.dms.risk_scorer import RiskScorer
from src.dms.state_tracker import DriverState


class TestRiskScorer:
    def test_no_risk(self):
        scorer = RiskScorer()
        state = DriverState(face_detected=True, perclos=0.0)
        assert scorer.compute(state) < 1.0
        assert scorer.risk_level(state) == "NONE"

    def test_high_perclos(self):
        scorer = RiskScorer()
        state = DriverState(face_detected=True, perclos=0.50)
        assert scorer.compute(state) > 2.0
        assert scorer.risk_level(state) in ("MEDIUM", "HIGH")

    def test_microsleeps_add_risk(self):
        scorer = RiskScorer()
        state = DriverState(
            face_detected=True, perclos=0.0, microsleep_count=3
        )
        assert scorer.compute(state) > 5.0

    def test_no_face_zero_risk(self):
        scorer = RiskScorer()
        state = DriverState(face_detected=False)
        assert scorer.compute(state) == 0.0


# ── AlertEngine ────────────────────────────────────────────────────

from src.dms.alert_engine import AlertEngine


class TestAlertEngine:
    def test_drowsy_alert(self):
        engine = AlertEngine(cooldown_seconds=0)
        state = DriverState(face_detected=True, perclos=0.50)
        alerts = engine.evaluate(state)
        assert len(alerts) > 0
        assert alerts[0].alert_type.value == "DROWSY"

    def test_cooldown_prevents_spam(self):
        engine = AlertEngine(cooldown_seconds=10)
        state = DriverState(face_detected=True, perclos=0.50)
        alerts1 = engine.evaluate(state)
        alerts2 = engine.evaluate(state)
        # First call should fire, second should be cooldown blocked
        assert len(alerts1) > 0
        assert len(alerts2) == 0

    def test_phone_alert(self):
        engine = AlertEngine(cooldown_seconds=0)
        state = DriverState(
            face_detected=True,
            phone_detected=True,
            current_phone_duration_sec=2.0,
        )
        alerts = engine.evaluate(state)
        phone_alerts = [a for a in alerts if a.alert_type.value == "PHONE"]
        assert len(phone_alerts) > 0

    def test_no_alert_without_face(self):
        engine = AlertEngine(cooldown_seconds=0)
        state = DriverState(face_detected=False)
        alerts = engine.evaluate(state)
        assert len(alerts) == 0


# ── FrameBuffer ────────────────────────────────────────────────────

from src.pipeline.buffer import FrameBuffer


class TestFrameBuffer:
    def test_write_and_read(self):
        buf = FrameBuffer()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        buf.update(frame, timestamp=1.0)
        packet = buf.get(timeout=1.0)
        assert packet is not None
        assert packet.sequence == 1

    def test_overwrite(self):
        buf = FrameBuffer()
        buf.update(np.zeros((1,)), timestamp=1.0)
        buf.update(np.ones((1,)), timestamp=2.0)
        packet = buf.get(timeout=1.0)
        # Should get the LATEST frame
        assert packet.sequence == 2

    def test_drop_counting(self):
        buf = FrameBuffer()
        # Write 10, read 1 → 9 dropped
        for i in range(10):
            buf.update(np.zeros((1,)), timestamp=float(i))
        buf.get(timeout=1.0)
        assert buf.frames_dropped == 9

    def test_thread_safety(self):
        """Concurrent writes and reads should not crash."""
        buf = FrameBuffer()
        errors = []

        def writer():
            try:
                for i in range(100):
                    buf.update(np.zeros((10, 10)), timestamp=float(i))
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(50):
                    buf.get(timeout=0.01)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(errors) == 0


# ── Config ─────────────────────────────────────────────────────────

from src.utils.config import DMSConfig


class TestConfig:
    def test_defaults(self):
        config = DMSConfig.defaults()
        assert config.perclos_threshold == 0.40
        assert config.capture_fps == 15.0

    def test_nested_get(self):
        config = DMSConfig.defaults()
        val = config.get("dms", "perclos", "threshold")
        assert val == 0.40

    def test_missing_key_returns_default(self):
        config = DMSConfig.defaults()
        val = config.get("nonexistent", "key", default=42)
        assert val == 42
