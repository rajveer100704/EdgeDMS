"""
YOLOv8-Face detection with landmark extraction.

Uses Ultralytics YOLOv8-Face for high-confidence face detection with
5-point facial landmarks (left_eye, right_eye, nose, left_mouth, right_mouth).

This module handles:
    1. Running YOLOv8 face detection (via Ultralytics or ONNX).
    2. Parsing raw model outputs into FaceDetection objects.
    3. Extracting eye ROIs from facial landmarks for the eye classifier.

Detection Pipeline:
    frame → preprocess → YOLO inference → NMS → FaceDetection list

Why YOLOv8-Face?
    - Integrated landmark detection (no separate landmark model needed).
    - Real-time on CPU at 320-416 input size.
    - Battle-tested in production systems.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.driver_selector import FaceDetection
from src.detection.preprocessing import (
    letterbox,
    preprocess_yolo,
    scale_boxes,
)

logger = logging.getLogger(__name__)


class FaceLandmarkDetector:
    """YOLOv8-Face detector with landmark extraction.

    Supports two backends:
        1. Ultralytics (default) — easiest setup, handles everything.
        2. ONNX Runtime — for production deployment via our InferenceBackend.

    Usage:
        detector = FaceLandmarkDetector(
            model_path="models/yolov8n-face.pt",
            backend="ultralytics",
        )
        faces = detector.detect(frame)
        for face in faces:
            print(face.bbox, face.confidence, face.landmarks)
    """

    def __init__(
        self,
        model_path: str = "models/yolov8n-face.pt",
        backend: str = "ultralytics",
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cpu",
    ):
        """Initialize face detector.

        Args:
            model_path: Path to model weights (.pt or .onnx).
            backend: "ultralytics" or "onnx".
            input_size: Model input resolution (H, W).
            conf_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            device: Inference device ("cpu" or "cuda").
        """
        self.model_path = model_path
        self.backend = backend
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        self._model = None
        self._inference_backend = None

    def load(self) -> None:
        """Load the face detection model."""
        if self.backend == "ultralytics":
            self._load_ultralytics()
        elif self.backend == "onnx":
            self._load_onnx()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """Detect faces in a frame.

        Args:
            frame: BGR frame (H, W, 3).

        Returns:
            List of FaceDetection objects sorted by area (largest first).
        """
        if self._model is None and self._inference_backend is None:
            logger.warning("[FaceDetector] Model not loaded, call load() first")
            return []

        try:
            if self.backend == "ultralytics":
                return self._detect_ultralytics(frame)
            else:
                return self._detect_onnx(frame)
        except Exception as e:
            logger.error(f"[FaceDetector] Detection failed: {e}")
            return []

    def extract_eye_rois(
        self,
        frame: np.ndarray,
        face: FaceDetection,
        expand_ratio: float = 1.8,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract left and right eye ROI crops from facial landmarks.

        Uses the 5-point landmark format from YOLOv8-Face:
            [0] = left eye, [1] = right eye, [2] = nose,
            [3] = left mouth, [4] = right mouth

        The ROI is expanded around each eye landmark to capture the
        full eye region including eyelids.

        Args:
            frame: Original BGR frame.
            face: FaceDetection with landmarks.
            expand_ratio: How much to expand the eye ROI relative to
                          inter-eye distance. Higher = larger crop.

        Returns:
            Tuple of (left_eye_roi, right_eye_roi). Either may be None
            if landmarks are unavailable or crop is out of bounds.
        """
        if face.landmarks is None or len(face.landmarks) < 2:
            # Fallback: estimate eye positions from bbox
            return self._estimate_eye_rois(frame, face)

        h, w = frame.shape[:2]
        landmarks = face.landmarks

        # Get eye landmark positions
        left_eye_pt = landmarks[0]   # (x, y)
        right_eye_pt = landmarks[1]  # (x, y)

        # Compute eye region size based on inter-eye distance
        eye_dist = np.linalg.norm(left_eye_pt - right_eye_pt)
        roi_size = int(eye_dist * expand_ratio / 2)

        if roi_size < 8:
            return None, None

        left_roi = self._crop_roi(frame, left_eye_pt, roi_size, (h, w))
        right_roi = self._crop_roi(frame, right_eye_pt, roi_size, (h, w))

        return left_roi, right_roi

    # ── Ultralytics backend ────────────────────────────────────────

    def _load_ultralytics(self) -> None:
        """Load model via Ultralytics library."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required. Install with: pip install ultralytics"
            )

        logger.info(f"[FaceDetector] Loading Ultralytics model: {self.model_path}")
        self._model = YOLO(self.model_path)
        logger.info("[FaceDetector] Model loaded successfully")

    def _detect_ultralytics(self, frame: np.ndarray) -> List[FaceDetection]:
        """Run detection using Ultralytics."""
        results = self._model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size[0],
            device=self.device,
            verbose=False,
        )

        faces = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())

                # Extract keypoints (landmarks) if available
                landmarks = None
                if hasattr(result, "keypoints") and result.keypoints is not None:
                    kpts = result.keypoints
                    if kpts.xy is not None and len(kpts.xy) > i:
                        landmarks = kpts.xy[i].cpu().numpy()

                faces.append(FaceDetection(
                    bbox=bbox,
                    confidence=conf,
                    landmarks=landmarks,
                ))

        # Sort by area (largest first — typically the driver)
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    # ── ONNX backend ──────────────────────────────────────────────

    def _load_onnx(self) -> None:
        """Load model via our InferenceBackend."""
        from src.inference.factory import BackendFactory, ModelConfig

        config = ModelConfig(
            model_path=self.model_path,
            name="face_detector",
            device=self.device,
            backend_type="onnx",
        )
        self._inference_backend = BackendFactory.create(config)

    def _detect_onnx(self, frame: np.ndarray) -> List[FaceDetection]:
        """Run detection using ONNX InferenceBackend."""
        from src.inference.types import InferenceInput

        # Preprocess
        tensor, scale, padding = preprocess_yolo(frame, self.input_size)
        inp = InferenceInput(tensor=tensor)

        # Infer
        outputs = self._inference_backend.infer([inp])
        if not outputs or not outputs[0].success:
            return []

        raw = outputs[0].raw_outputs[0]  # (1, num_detections, 6+) or transposed

        # Parse YOLO output format
        return self._parse_yolo_output(
            raw, scale, padding, frame.shape[:2]
        )

    def _parse_yolo_output(
        self,
        raw_output: np.ndarray,
        scale: float,
        padding: Tuple[int, int],
        original_shape: Tuple[int, int],
    ) -> List[FaceDetection]:
        """Parse raw YOLOv8 output tensor into FaceDetection objects.

        YOLOv8 output format: (1, 5+num_classes+landmarks, num_anchors)
        where each detection has: [x_center, y_center, w, h, conf, landmarks...]
        """
        # Handle different output shapes
        if raw_output.ndim == 3:
            raw_output = raw_output[0]  # Remove batch dim

        # YOLOv8 outputs (num_features, num_detections) — transpose if needed
        if raw_output.shape[0] < raw_output.shape[1]:
            raw_output = raw_output.T

        faces = []
        for det in raw_output:
            if len(det) < 5:
                continue

            # Parse based on output format
            cx, cy, w, h = det[0], det[1], det[2], det[3]
            conf = det[4] if len(det) > 4 else 0.0

            # For YOLOv8 with classes, conf might be at index 4
            # and class scores start at 5
            if len(det) > 5 and conf < 0.01:
                # Maybe confidence is the max class score
                conf = float(np.max(det[4:5]))

            if conf < self.conf_threshold:
                continue

            # Convert center format to corner format
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            bbox = np.array([x1, y1, x2, y2])

            # Extract landmarks if present (after confidence + classes)
            landmarks = None
            if len(det) >= 15:  # 4 bbox + 1 conf + 10 landmark coords (5 points × 2)
                lm_data = det[5:15].reshape(5, 2)
                # Scale landmarks back to original frame
                lm_data[:, 0] = (lm_data[:, 0] - padding[0]) / scale
                lm_data[:, 1] = (lm_data[:, 1] - padding[1]) / scale
                landmarks = lm_data

            # Scale bbox to original frame coordinates
            bbox = scale_boxes(
                bbox.reshape(1, 4), scale, padding, original_shape
            )[0]

            faces.append(FaceDetection(
                bbox=bbox,
                confidence=conf,
                landmarks=landmarks,
            ))

        # NMS
        faces = self._nms(faces)

        # Sort by area
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def _nms(self, faces: List[FaceDetection]) -> List[FaceDetection]:
        """Apply Non-Maximum Suppression."""
        if len(faces) <= 1:
            return faces

        boxes = np.array([f.bbox for f in faces])
        scores = np.array([f.confidence for f in faces])

        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )

        if len(indices) == 0:
            return []

        indices = indices.flatten()
        return [faces[i] for i in indices]

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _crop_roi(
        frame: np.ndarray,
        center: np.ndarray,
        half_size: int,
        frame_hw: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        """Crop a square ROI around a center point."""
        h, w = frame_hw
        cx, cy = int(center[0]), int(center[1])

        x1 = max(0, cx - half_size)
        y1 = max(0, cy - half_size)
        x2 = min(w, cx + half_size)
        y2 = min(h, cy + half_size)

        if x2 - x1 < 4 or y2 - y1 < 4:
            return None

        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _estimate_eye_rois(
        frame: np.ndarray,
        face: FaceDetection,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Fallback: estimate eye positions from face bounding box.

        Uses anatomical proportions:
            - Eyes are at ~30% from top of face
            - Left eye at ~30% from left, right eye at ~70% from left
        """
        x1, y1 = int(face.x1), int(face.y1)
        w, h_face = int(face.width), int(face.height)

        eye_y = y1 + int(h_face * 0.30)
        eye_h = max(int(h_face * 0.15), 8)
        eye_w = max(int(w * 0.25), 8)

        # Left eye
        left_x = x1 + int(w * 0.18)
        left_roi = frame[
            max(0, eye_y - eye_h) : eye_y + eye_h,
            max(0, left_x) : left_x + eye_w,
        ]

        # Right eye
        right_x = x1 + int(w * 0.55)
        right_roi = frame[
            max(0, eye_y - eye_h) : eye_y + eye_h,
            max(0, right_x) : right_x + eye_w,
        ]

        left_roi = left_roi.copy() if left_roi.size > 0 else None
        right_roi = right_roi.copy() if right_roi.size > 0 else None

        return left_roi, right_roi
