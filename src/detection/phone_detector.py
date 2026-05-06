"""
Phone-in-hand detector using YOLOv8.

Detects phone usage by the driver. Uses a pretrained YOLOv8 model
fine-tuned on phone detection datasets (Open Images phone subset).

Design Decision:
    DO NOT train from scratch. Use pretrained YOLO and fine-tune on
    a small phone-in-hand dataset. This gives us 90%+ accuracy with
    minimal effort.

Phone proximity check:
    Just detecting a phone in the frame isn't enough — it needs to be
    NEAR the driver's face/hands. A phone on the dashboard or in a
    passenger's hand should NOT trigger an alert.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.detection.driver_selector import FaceDetection
from src.detection.preprocessing import preprocess_yolo, scale_boxes

logger = logging.getLogger(__name__)


@dataclass
class PhoneDetection:
    """A detected phone instance."""

    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float((self.bbox[0] + self.bbox[2]) / 2),
            float((self.bbox[1] + self.bbox[3]) / 2),
        )

    @property
    def area(self) -> float:
        return float(
            (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
        )


class PhoneDetector:
    """Detects phone usage near the driver.

    Supports:
        1. Ultralytics YOLO model
        2. ONNX backend via InferenceBackend
        3. Disabled mode (returns no detections) for development

    Usage:
        detector = PhoneDetector(model_path="models/yolov8n-phone.onnx")
        detector.load()

        is_using_phone = detector.detect_near_driver(frame, driver_face)
    """

    # COCO class IDs for phone-related objects
    PHONE_CLASS_ID = 67  # "cell phone" in COCO

    def __init__(
        self,
        model_path: Optional[str] = None,
        backend: str = "ultralytics",
        input_size: Tuple[int, int] = (416, 416),
        conf_threshold: float = 0.4,
        device: str = "cpu",
        enabled: bool = True,
    ):
        self.model_path = model_path
        self.backend = backend
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.device = device
        self.enabled = enabled

        self._model = None
        self._inference_backend = None
        self._loaded = False

    def load(self) -> None:
        """Load the phone detection model."""
        if not self.enabled or self.model_path is None:
            logger.info("[PhoneDetector] Disabled or no model path. Skipping.")
            self._loaded = True
            return

        try:
            if self.backend == "ultralytics":
                self._load_ultralytics()
            else:
                self._load_onnx()
            self._loaded = True
        except Exception as e:
            logger.warning(f"[PhoneDetector] Load failed: {e}. Disabling.")
            self.enabled = False
            self._loaded = True

    def detect(self, frame: np.ndarray) -> List[PhoneDetection]:
        """Detect all phones in the frame.

        Args:
            frame: BGR frame.

        Returns:
            List of PhoneDetection objects.
        """
        if not self.enabled or not self._loaded:
            return []

        try:
            if self.backend == "ultralytics" and self._model is not None:
                return self._detect_ultralytics(frame)
            elif self._inference_backend is not None:
                return self._detect_onnx(frame)
            return []
        except Exception as e:
            logger.error(f"[PhoneDetector] Detection failed: {e}")
            return []

    def detect_near_driver(
        self,
        frame: np.ndarray,
        driver_face: Optional[FaceDetection],
        proximity_ratio: float = 2.0,
    ) -> bool:
        """Check if a phone is detected near the driver's face.

        Args:
            frame: BGR frame.
            driver_face: The driver's face detection (for proximity check).
            proximity_ratio: How far from the face a phone can be and still
                             count. 2.0 = within 2x the face width.

        Returns:
            True if phone is detected near the driver.
        """
        if driver_face is None:
            return False

        phones = self.detect(frame)
        if not phones:
            return False

        # Check proximity to driver face
        face_cx, face_cy = driver_face.center
        max_distance = driver_face.width * proximity_ratio

        for phone in phones:
            phone_cx, phone_cy = phone.center
            distance = (
                (phone_cx - face_cx) ** 2 + (phone_cy - face_cy) ** 2
            ) ** 0.5

            if distance < max_distance:
                logger.debug(
                    f"[PhoneDetector] Phone near driver "
                    f"(dist={distance:.0f}, max={max_distance:.0f})"
                )
                return True

        return False

    # ── Backends ───────────────────────────────────────────────────

    def _load_ultralytics(self) -> None:
        from ultralytics import YOLO

        logger.info(f"[PhoneDetector] Loading model: {self.model_path}")
        self._model = YOLO(self.model_path)

    def _detect_ultralytics(self, frame: np.ndarray) -> List[PhoneDetection]:
        results = self._model(
            frame,
            conf=self.conf_threshold,
            imgsz=self.input_size[0],
            device=self.device,
            verbose=False,
            classes=[self.PHONE_CLASS_ID],  # Only detect phones
        )

        phones = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                phones.append(PhoneDetection(bbox=bbox, confidence=conf))

        return phones

    def _load_onnx(self) -> None:
        from src.inference.factory import BackendFactory, ModelConfig

        config = ModelConfig(
            model_path=self.model_path,
            name="phone_detector",
            device=self.device,
            backend_type="onnx",
        )
        self._inference_backend = BackendFactory.create(config)

    def _detect_onnx(self, frame: np.ndarray) -> List[PhoneDetection]:
        from src.inference.types import InferenceInput

        tensor, scale, padding = preprocess_yolo(frame, self.input_size)
        inp = InferenceInput(tensor=tensor)
        outputs = self._inference_backend.infer([inp])

        if not outputs or not outputs[0].success:
            return []

        raw = outputs[0].raw_outputs[0]
        return self._parse_phone_output(raw, scale, padding, frame.shape[:2])

    def _parse_phone_output(
        self,
        raw_output: np.ndarray,
        scale: float,
        padding: Tuple[int, int],
        original_shape: Tuple[int, int],
    ) -> List[PhoneDetection]:
        """Parse YOLO output for phone detections."""
        if raw_output.ndim == 3:
            raw_output = raw_output[0]

        if raw_output.shape[0] < raw_output.shape[1]:
            raw_output = raw_output.T

        phones = []
        for det in raw_output:
            if len(det) < 6:
                continue

            cx, cy, w, h = det[0], det[1], det[2], det[3]

            # Find phone class confidence
            class_scores = det[4:]
            if len(class_scores) <= self.PHONE_CLASS_ID:
                continue

            conf = float(class_scores[self.PHONE_CLASS_ID])
            if conf < self.conf_threshold:
                continue

            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            bbox = np.array([x1, y1, x2, y2])
            bbox = scale_boxes(
                bbox.reshape(1, 4), scale, padding, original_shape
            )[0]

            phones.append(PhoneDetection(bbox=bbox, confidence=conf))

        return phones
