"""
Driver selection logic for multi-face scenarios.

In a real cabin camera, multiple faces may be visible:
    - Driver (steering position)
    - Front passenger
    - Back-seat passengers

The system MUST isolate the driver and ignore everyone else.
Getting this wrong means alerting on the wrong person — a critical failure.

Selection Strategy (configurable):
    1. "largest" — Largest bounding box (closest to camera = driver seat).
    2. "central" — Face closest to frame center.
    3. "largest_central" (default) — Weighted combination of both.
       Score = bbox_area + center_weight * center_proximity

Temporal Consistency:
    The selector maintains the previously selected driver bbox and applies
    an IoU (Intersection over Union) continuity bonus to prevent flickering
    between faces when the driver leans, shifts, or the camera angle changes.
    This approximates lightweight face tracking without a full tracker.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    """A single detected face with metadata.

    Attributes:
        bbox: Bounding box [x1, y1, x2, y2] in original frame coordinates.
        confidence: Detection confidence (0-1).
        landmarks: Optional facial landmarks (N, 2) array.
                   5-point (YOLO-Face) or 68-point (dlib) format.
    """

    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    landmarks: Optional[np.ndarray] = None

    @property
    def x1(self) -> float:
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        return float(self.bbox[3])

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x1 + self.width / 2, self.y1 + self.height / 2)

    def bbox_xyxy(self) -> Tuple[int, int, int, int]:
        """Return bbox as integer (x1, y1, x2, y2) for drawing."""
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    def bbox_xywh(self) -> Tuple[int, int, int, int]:
        """Return bbox as (x, y, w, h) for OpenCV drawing."""
        return (int(self.x1), int(self.y1), int(self.width), int(self.height))


class DriverSelector:
    """Selects the driver face from multiple detections.

    Includes temporal consistency via IoU tracking — the previously selected
    driver face gets a continuity bonus so the system doesn't flicker between
    faces when the driver leans or camera angle changes.

    Usage:
        selector = DriverSelector(method="largest_central")
        driver = selector.select(faces, frame_shape=(480, 640))
    """

    def __init__(
        self,
        method: str = "largest_central",
        center_weight: float = 0.5,
        min_confidence: float = 0.5,
        temporal_iou_bonus: float = 0.3,
    ):
        """Initialize driver selector.

        Args:
            method: Selection method ("largest", "central", "largest_central").
            center_weight: Weight for center proximity in combined scoring.
                           0.0 = size only, 1.0 = balanced.
            min_confidence: Minimum detection confidence to consider.
            temporal_iou_bonus: Bonus weight for IoU overlap with previous
                                driver face. Prevents flickering.
        """
        self.method = method
        self.center_weight = center_weight
        self.min_confidence = min_confidence
        self.temporal_iou_bonus = temporal_iou_bonus

        # Temporal tracking state
        self._prev_driver_bbox: Optional[np.ndarray] = None

    def select(
        self,
        faces: List[FaceDetection],
        frame_shape: Tuple[int, int],
    ) -> Optional[FaceDetection]:
        """Select the driver face from a list of detections.

        Args:
            faces: List of detected faces.
            frame_shape: (height, width) of the frame.

        Returns:
            The selected driver face, or None if no valid face found.
        """
        # Filter by confidence
        valid = [f for f in faces if f.confidence >= self.min_confidence]

        if not valid:
            self._prev_driver_bbox = None
            return None

        if len(valid) == 1:
            self._prev_driver_bbox = valid[0].bbox.copy()
            return valid[0]

        # Multi-face scenario — apply selection logic
        if self.method == "largest":
            selected = max(valid, key=lambda f: f.area)
        elif self.method == "central":
            selected = self._select_central(valid, frame_shape)
        else:
            selected = self._select_largest_central(valid, frame_shape)

        self._prev_driver_bbox = selected.bbox.copy()
        return selected

    def _select_central(
        self,
        faces: List[FaceDetection],
        frame_shape: Tuple[int, int],
    ) -> FaceDetection:
        """Select face closest to frame center."""
        h, w = frame_shape
        cx, cy = w / 2, h / 2

        def distance_to_center(face: FaceDetection) -> float:
            fx, fy = face.center
            return ((fx - cx) ** 2 + (fy - cy) ** 2) ** 0.5

        return min(faces, key=distance_to_center)

    def _select_largest_central(
        self,
        faces: List[FaceDetection],
        frame_shape: Tuple[int, int],
    ) -> FaceDetection:
        """Select using weighted combination of size, centrality, and temporal IoU.

        Score = normalized_area
              + center_weight × normalized_proximity
              + temporal_iou_bonus × IoU_with_previous_driver
        """
        h, w = frame_shape
        cx, cy = w / 2, h / 2
        max_distance = ((cx) ** 2 + (cy) ** 2) ** 0.5  # corner distance

        # Compute areas and distances
        areas = np.array([f.area for f in faces])
        distances = np.array([
            ((f.center[0] - cx) ** 2 + (f.center[1] - cy) ** 2) ** 0.5
            for f in faces
        ])

        # Normalize to [0, 1]
        max_area = areas.max() if areas.max() > 0 else 1.0
        norm_areas = areas / max_area
        # Invert distance (closer = higher score)
        norm_proximity = 1.0 - (distances / max(max_distance, 1.0))

        # Combined score
        scores = norm_areas + self.center_weight * norm_proximity

        # Temporal consistency: IoU bonus with previous driver
        if self._prev_driver_bbox is not None and self.temporal_iou_bonus > 0:
            iou_scores = np.array([
                self._compute_iou(f.bbox, self._prev_driver_bbox)
                for f in faces
            ])
            scores += self.temporal_iou_bonus * iou_scores

        best_idx = int(np.argmax(scores))

        if len(faces) > 1:
            logger.debug(
                f"[DriverSelector] {len(faces)} faces detected, "
                f"selected idx={best_idx} (score={scores[best_idx]:.2f})"
            )

        return faces[best_idx]

    @staticmethod
    def _compute_iou(bbox_a: np.ndarray, bbox_b: np.ndarray) -> float:
        """Compute Intersection over Union between two [x1,y1,x2,y2] bboxes."""
        x1 = max(float(bbox_a[0]), float(bbox_b[0]))
        y1 = max(float(bbox_a[1]), float(bbox_b[1]))
        x2 = min(float(bbox_a[2]), float(bbox_b[2]))
        y2 = min(float(bbox_a[3]), float(bbox_b[3]))

        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if intersection == 0.0:
            return 0.0

        area_a = max(0.0, float(bbox_a[2] - bbox_a[0])) * max(0.0, float(bbox_a[3] - bbox_a[1]))
        area_b = max(0.0, float(bbox_b[2] - bbox_b[0])) * max(0.0, float(bbox_b[3] - bbox_b[1]))
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0
