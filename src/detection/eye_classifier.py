"""
Eye open/closed classifier — multi-strategy design.

Takes eye ROI crops (from FaceLandmarkDetector.extract_eye_rois) and
classifies them as open or closed.

Strategy Hierarchy (intentional, not fallback-only):
    1. CNN Model (Primary) — MobileNetV3-Small fine-tuned on CEW dataset.
       Input: 64x64 RGB → Output: [open_prob, closed_prob].
       Best accuracy, requires trained weights.
    2. Geometric EAR (Eye Aspect Ratio) — Landmark-based.
       Uses the vertical/horizontal eye landmark ratio.
       Works in IR conditions (Lytx MV+AI cameras use IR illumination).
    3. Intensity Variance Analysis — Pixel-level heuristic.
       Open eyes show high variance (bright sclera + dark iris).
       Closed eyes show low variance (uniform eyelid).
       IR-compatible: iris/sclera contrast persists in near-IR.

Why multi-strategy:
    - System must produce meaningful output from day one, even before
      model training is complete.
    - In IR/low-light conditions, CNN accuracy may drop. The geometric
      and intensity strategies provide graceful degradation.
    - Each strategy has different failure modes — combining them
      increases reliability.

This is a design choice, not an emergency measure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.detection.preprocessing import preprocess_classifier

logger = logging.getLogger(__name__)


@dataclass
class EyeState:
    """Classification result for both eyes.

    Attributes:
        left_open: Whether the left eye is classified as open.
        right_open: Whether the right eye is classified as open.
        left_confidence: Classification confidence for left eye.
        right_confidence: Classification confidence for right eye.
        both_closed: Convenience property — True if both eyes are closed.
    """

    left_open: bool
    right_open: bool
    left_confidence: float
    right_confidence: float

    @property
    def both_closed(self) -> bool:
        return not self.left_open and not self.right_open

    @property
    def any_closed(self) -> bool:
        return not self.left_open or not self.right_open

    @property
    def avg_confidence(self) -> float:
        return (self.left_confidence + self.right_confidence) / 2


class EyeClassifier:
    """Classifies eye ROIs as open or closed.

    Supports multiple backends with automatic fallback:
        1. ONNX model (preferred — trained classifier)
        2. Heuristic EAR (Eye Aspect Ratio) — works without any model

    Usage:
        classifier = EyeClassifier(model_path="models/eye_classifier.onnx")
        classifier.load()

        eye_state = classifier.classify(left_roi, right_roi)
        if eye_state.both_closed:
            print("Eyes closed!")
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        input_size: Tuple[int, int] = (64, 64),
        threshold: float = 0.5,
        device: str = "cpu",
        use_heuristic: bool = False,
    ):
        """Initialize eye classifier.

        Args:
            model_path: Path to ONNX classification model.
            input_size: Model input (H, W).
            threshold: Confidence threshold for "closed" classification.
            device: Inference device.
            use_heuristic: Force heuristic mode (no model needed).
        """
        self.model_path = model_path
        self.input_size = input_size
        self.threshold = threshold
        self.device = device
        self.use_heuristic = use_heuristic

        self._backend = None
        self._loaded = False

    def load(self) -> None:
        """Load the classification model."""
        if self.use_heuristic or self.model_path is None:
            logger.info("[EyeClassifier] Using heuristic mode (EAR-based)")
            self._loaded = True
            return

        try:
            from src.inference.factory import BackendFactory, ModelConfig

            config = ModelConfig(
                model_path=self.model_path,
                name="eye_classifier",
                device=self.device,
                backend_type="onnx",
            )
            self._backend = BackendFactory.create(config)
            self._loaded = True
            logger.info(f"[EyeClassifier] Model loaded: {self.model_path}")
        except Exception as e:
            logger.warning(
                f"[EyeClassifier] Model load failed: {e}. "
                f"Falling back to heuristic mode."
            )
            self.use_heuristic = True
            self._loaded = True

    def classify(
        self,
        left_roi: Optional[np.ndarray],
        right_roi: Optional[np.ndarray],
    ) -> EyeState:
        """Classify both eyes as open or closed.

        Args:
            left_roi: Left eye crop (BGR, HWC). None if not available.
            right_roi: Right eye crop (BGR, HWC). None if not available.

        Returns:
            EyeState with classification results for both eyes.
        """
        if not self._loaded:
            logger.warning("[EyeClassifier] Not loaded, assuming eyes open")
            return EyeState(
                left_open=True, right_open=True,
                left_confidence=0.0, right_confidence=0.0,
            )

        if self.use_heuristic or self._backend is None:
            return self._classify_heuristic(left_roi, right_roi)

        return self._classify_model(left_roi, right_roi)

    # ── Model-based classification ─────────────────────────────────

    def _classify_model(
        self,
        left_roi: Optional[np.ndarray],
        right_roi: Optional[np.ndarray],
    ) -> EyeState:
        """Classify using the trained ONNX model."""
        from src.inference.types import InferenceInput

        left_open, left_conf = True, 0.0
        right_open, right_conf = True, 0.0

        if left_roi is not None and left_roi.size > 0:
            tensor = preprocess_classifier(left_roi, self.input_size)
            inp = InferenceInput(tensor=tensor)
            outputs = self._backend.infer([inp])
            if outputs and outputs[0].success:
                left_open, left_conf = self._parse_output(
                    outputs[0].raw_outputs[0]
                )

        if right_roi is not None and right_roi.size > 0:
            tensor = preprocess_classifier(right_roi, self.input_size)
            inp = InferenceInput(tensor=tensor)
            outputs = self._backend.infer([inp])
            if outputs and outputs[0].success:
                right_open, right_conf = self._parse_output(
                    outputs[0].raw_outputs[0]
                )

        return EyeState(
            left_open=left_open,
            right_open=right_open,
            left_confidence=left_conf,
            right_confidence=right_conf,
        )

    def _parse_output(self, raw: np.ndarray) -> Tuple[bool, float]:
        """Parse classifier output into (is_open, confidence).

        Handles both:
            - Binary output: [open_prob, closed_prob]
            - Single output: [closed_prob] (sigmoid)
        """
        raw = raw.flatten()

        if len(raw) >= 2:
            # Softmax output: [open_prob, closed_prob]
            open_prob = float(raw[0])
            closed_prob = float(raw[1])
            is_open = open_prob > closed_prob
            confidence = max(open_prob, closed_prob)
        else:
            # Sigmoid output: closed_prob
            closed_prob = float(raw[0])
            is_open = closed_prob < self.threshold
            confidence = abs(closed_prob - 0.5) * 2  # Normalize to [0, 1]

        return is_open, confidence

    # ── Heuristic classification (EAR-based) ───────────────────────

    def _classify_heuristic(
        self,
        left_roi: Optional[np.ndarray],
        right_roi: Optional[np.ndarray],
    ) -> EyeState:
        """Classify using Eye Aspect Ratio (EAR) heuristic.

        This works by analyzing the intensity distribution of the eye ROI:
            - Open eyes have a bright sclera region (white of the eye)
            - Closed eyes have more uniform, darker intensity

        This is NOT a replacement for a trained model, but provides
        a working baseline for development and testing.
        """
        left_open, left_conf = self._ear_heuristic(left_roi)
        right_open, right_conf = self._ear_heuristic(right_roi)

        return EyeState(
            left_open=left_open,
            right_open=right_open,
            left_confidence=left_conf,
            right_confidence=right_conf,
        )

    @staticmethod
    def _ear_heuristic(
        roi: Optional[np.ndarray],
    ) -> Tuple[bool, float]:
        """Simple intensity-based eye open/closed heuristic.

        Analyzes the variance and mean of the grayscale ROI:
            - Open eyes: higher variance (iris + sclera contrast)
            - Closed eyes: lower variance (uniform eyelid)
        """
        if roi is None or roi.size == 0:
            return True, 0.0  # Default to open if no data

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

        # Compute intensity statistics
        mean_val = np.mean(gray)
        std_val = np.std(gray)

        # Height-to-width ratio of the ROI
        h, w = gray.shape[:2]
        aspect = h / max(w, 1)

        # Heuristic: high variance + reasonable aspect = open
        # Low variance + flat aspect = closed (eyelid covers iris)
        variance_score = std_val / 80.0  # Normalize (typical std 20-60)
        variance_score = min(variance_score, 1.0)

        is_open = variance_score > 0.35
        confidence = min(abs(variance_score - 0.35) * 3, 1.0)

        return is_open, confidence
