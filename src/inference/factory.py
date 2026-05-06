"""
Health-aware backend factory with automatic fallback.

This is the production reliability layer. In a real deployment:
    - TensorRT engine may fail to deserialize (wrong GPU architecture).
    - CUDA may OOM on a shared device.
    - A model file may be corrupted after a bad deploy.

The factory handles all of this. It tries backends in priority order,
runs self_test() on each, and falls back gracefully. The pipeline never
knows which backend is active — it just calls infer().

Fallback Chain:
    TensorRT (if available) → ONNX GPU → ONNX CPU

This is what interviewers love: not that you built TRT, but that you
designed the system to survive TRT failing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .base import InferenceBackend
from .onnx_backend import ONNXBackend

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a single model's backend selection.

    Attributes:
        model_path: Path to the model file (.onnx, .engine, .pt).
        name: Human-readable model name for logging ("face", "eye", "phone").
        device: Preferred device ("cpu", "cuda").
        backend_type: Preferred backend ("onnx", "trt", "auto").
                      "auto" = try TRT first, fall back to ONNX.
        warmup_runs: Number of warmup iterations after loading.
        onnx_path: Explicit ONNX fallback path (if different from model_path).
    """

    model_path: str
    name: str = "model"
    device: str = "cpu"
    backend_type: str = "auto"
    warmup_runs: int = 3
    onnx_path: Optional[str] = None


class BackendFactory:
    """Creates inference backends with health-checking and fallback.

    Usage:
        config = ModelConfig(
            model_path="models/yolov8n-face.onnx",
            name="face_detector",
            device="cpu",
        )
        backend = BackendFactory.create(config)
        # backend is guaranteed to be loaded, warmed up, and self-tested
        # or an exception is raised if ALL backends fail.
    """

    @staticmethod
    def create(config: ModelConfig) -> InferenceBackend:
        """Create and validate an inference backend.

        Tries backends in priority order based on config.backend_type.
        Each candidate is loaded, self-tested, and warmed up.
        First passing backend is returned.

        Args:
            config: Model configuration specifying path, device, and preferences.

        Returns:
            A loaded, warmed-up, self-tested InferenceBackend.

        Raises:
            RuntimeError: If all backend candidates fail.
        """
        candidates = BackendFactory._build_candidate_list(config)

        for backend_cls, kwargs, label in candidates:
            try:
                logger.info(f"[Factory] Trying {label} for '{config.name}'...")
                backend = backend_cls(**kwargs)
                backend.load_model()

                if not backend.self_test():
                    logger.warning(f"[Factory] {label} self-test failed, skipping")
                    continue

                backend.warmup(runs=config.warmup_runs)
                logger.info(
                    f"[Factory] ✓ '{config.name}' using {label} "
                    f"(avg warmup: {backend.avg_latency_ms:.1f}ms)"
                )
                return backend

            except Exception as e:
                logger.warning(f"[Factory] {label} failed: {e}")
                continue

        raise RuntimeError(
            f"All backends failed for model '{config.name}'. "
            f"Tried: {[label for _, _, label in candidates]}"
        )

    @staticmethod
    def _build_candidate_list(config: ModelConfig) -> list:
        """Build ordered list of (BackendClass, kwargs, label) tuples."""
        candidates = []

        if config.backend_type in ("trt", "auto"):
            # Attempt TensorRT (import-guarded)
            try:
                from .trt_backend import TensorRTBackend

                candidates.append((
                    TensorRTBackend,
                    {
                        "model_path": config.model_path,
                        "device": "cuda",
                        "name": f"{config.name}_trt",
                    },
                    "TensorRT",
                ))
            except ImportError:
                logger.debug("[Factory] TensorRT not available, skipping")

        if config.backend_type in ("onnx", "auto"):
            # ONNX with CUDA (if device=cuda)
            if config.device == "cuda":
                onnx_path = config.onnx_path or config.model_path
                candidates.append((
                    ONNXBackend,
                    {
                        "model_path": onnx_path,
                        "device": "cuda",
                        "name": f"{config.name}_onnx_gpu",
                    },
                    "ONNX-GPU",
                ))

            # ONNX CPU — always available as final fallback
            onnx_path = config.onnx_path or config.model_path
            candidates.append((
                ONNXBackend,
                {
                    "model_path": onnx_path,
                    "device": "cpu",
                    "name": f"{config.name}_onnx_cpu",
                },
                "ONNX-CPU",
            ))

        if not candidates:
            # Direct ONNX CPU as absolute fallback
            candidates.append((
                ONNXBackend,
                {
                    "model_path": config.model_path,
                    "device": "cpu",
                    "name": f"{config.name}_onnx_cpu",
                },
                "ONNX-CPU (fallback)",
            ))

        return candidates
