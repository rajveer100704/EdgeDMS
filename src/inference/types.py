"""
Structured I/O types for the inference layer.

Every model call in the system uses these types to enforce a consistent contract
across backends (ONNX, TensorRT, PyTorch). This prevents the silent coupling
that breaks most ML systems — where one model returns raw numpy and another
returns a dict, and the pipeline code becomes a mess of isinstance checks.

Design Decision:
    - InferenceInput carries both the preprocessed tensor AND raw metadata.
    - InferenceOutput always includes latency_ms — production visibility is mandatory.
    - batch_infer is the primary interface; single inference is batch=1.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class InferenceInput:
    """Structured input for any inference backend.

    Attributes:
        tensor: Preprocessed input tensor ready for model consumption.
                Shape must match model's expected input (e.g., [1, 3, 640, 640]).
        metadata: Optional context propagated through the pipeline.
                  Carries camera_id, frame_timestamp, sequence_number, etc.
                  Never used by the backend itself — only by downstream consumers.
    """

    tensor: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.tensor, np.ndarray):
            raise TypeError(
                f"tensor must be np.ndarray, got {type(self.tensor).__name__}"
            )


@dataclass
class InferenceOutput:
    """Structured output from any inference backend.

    Attributes:
        raw_outputs: List of raw model output tensors (multi-head models
                     produce multiple outputs).
        latency_ms: Wall-clock inference time in milliseconds.
                    Measured inside the backend — not affected by queue wait.
        backend_name: Which backend produced this result ("onnx", "trt", "torch").
                      Critical for debugging mixed-backend deployments.
        metadata: Propagated from InferenceInput — allows tracing a result
                  back to its source frame.
        success: Whether inference completed without error.
        error: Error message if inference failed (backend returns gracefully
               instead of crashing the pipeline).
    """

    raw_outputs: List[np.ndarray]
    latency_ms: float
    backend_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None

    @property
    def primary_output(self) -> np.ndarray:
        """Convenience accessor for single-output models."""
        if not self.raw_outputs:
            raise ValueError("No outputs available")
        return self.raw_outputs[0]


class InferenceTimer:
    """Context manager for precise inference timing.

    Usage:
        with InferenceTimer() as timer:
            result = session.run(...)
        print(f"Took {timer.elapsed_ms:.2f}ms")
    """

    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0

    def __enter__(self) -> "InferenceTimer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.end_time = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000.0
