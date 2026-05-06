"""
Shared preprocessing utilities for all detection models.

Centralizes frame → tensor conversion so backends receive clean input
and preprocessing logic isn't scattered across detector files.

Key Operations:
    1. Letterbox resize — preserves aspect ratio without distortion.
    2. BGR → RGB conversion (OpenCV loads BGR, models expect RGB).
    3. Normalize to [0, 1] and apply channel-first transpose (HWC → CHW).
    4. Add batch dimension.

Design Decision:
    Preprocessing is OUTSIDE the inference backend. This is intentional:
    - Backend handles tensor → tensor (pure inference).
    - Preprocessing handles frame → tensor (domain-specific).
    - This makes backends testable with raw tensors.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def letterbox(
    frame: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize frame with letterboxing to preserve aspect ratio.

    Adds gray padding to reach target_size without distortion.
    This is critical for YOLO — distorted input degrades detection.

    Args:
        frame: Input BGR frame (H, W, C).
        target_size: Target (height, width).
        color: Padding color (default: YOLO gray).

    Returns:
        Tuple of:
            - Letterboxed frame (target_h, target_w, 3).
            - Scale ratio used for resizing.
            - Padding offsets (pad_x, pad_y) for bbox coordinate recovery.
    """
    h, w = frame.shape[:2]
    target_h, target_w = target_size

    # Compute scale to fit within target while preserving aspect ratio
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create padded canvas
    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    return canvas, scale, (pad_x, pad_y)


def preprocess_yolo(
    frame: np.ndarray,
    input_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Full preprocessing pipeline for YOLO models.

    frame (BGR, HWC, uint8) → tensor (RGB, NCHW, float32)

    Args:
        frame: Raw BGR frame from camera.
        input_size: Model input (H, W).

    Returns:
        Tuple of:
            - Preprocessed tensor (1, 3, H, W) float32 [0, 1].
            - Scale ratio for coordinate recovery.
            - Padding offsets (pad_x, pad_y).
    """
    # Letterbox resize
    letterboxed, scale, padding = letterbox(frame, input_size)

    # BGR → RGB
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1]
    normalized = rgb.astype(np.float32) / 255.0

    # HWC → CHW
    transposed = normalized.transpose(2, 0, 1)

    # Add batch dimension: (3, H, W) → (1, 3, H, W)
    tensor = np.expand_dims(transposed, axis=0)

    return tensor, scale, padding


def preprocess_classifier(
    roi: np.ndarray,
    input_size: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Preprocess an ROI crop for a classification model.

    Used for eye open/closed classifier. Simpler than YOLO preprocessing
    because classifiers don't need letterboxing.

    Args:
        roi: Cropped BGR region (H, W, C).
        input_size: Model input (H, W).

    Returns:
        Preprocessed tensor (1, 3, H, W) float32 [0, 1].
    """
    if roi.size == 0:
        return np.zeros((1, 3, *input_size), dtype=np.float32)

    resized = cv2.resize(roi, (input_size[1], input_size[0]))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    transposed = normalized.transpose(2, 0, 1)
    return np.expand_dims(transposed, axis=0)


def scale_boxes(
    boxes: np.ndarray,
    scale: float,
    padding: Tuple[int, int],
    original_shape: Tuple[int, int],
) -> np.ndarray:
    """Scale bounding boxes from letterboxed coordinates to original frame.

    Args:
        boxes: Bounding boxes in letterboxed space (N, 4) [x1, y1, x2, y2].
        scale: Scale ratio from letterboxing.
        padding: (pad_x, pad_y) from letterboxing.
        original_shape: (height, width) of original frame.

    Returns:
        Boxes in original frame coordinates (N, 4) [x1, y1, x2, y2].
    """
    if boxes.size == 0:
        return boxes

    pad_x, pad_y = padding
    boxes = boxes.copy().astype(np.float32)

    # Remove padding offset
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y

    # Reverse scale
    boxes /= scale

    # Clip to frame boundaries
    h, w = original_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

    return boxes
