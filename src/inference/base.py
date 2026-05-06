"""
Abstract base class for all inference backends.

This is the single most important interface in the system. Every model
execution — face detection, eye classification, phone detection — flows
through an InferenceBackend implementation.

Design Principles:
    1. Backends are PURE INFERENCE — no preprocessing, no postprocessing.
       The pipeline handles frame → tensor conversion; the backend handles
       tensor → tensor conversion.
    2. Every backend MUST track its own latency internally.
    3. Every backend MUST implement warmup() — first-inference spikes are
       a production killer (ONNX graph compilation, TRT plan loading).
    4. self_test() validates the backend can actually run inference.
       This is called during factory initialization, not in the hot path.
    5. Backends return InferenceOutput even on failure — they never raise
       into the pipeline. The pipeline checks output.success instead.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from .types import InferenceInput, InferenceOutput, InferenceTimer

logger = logging.getLogger(__name__)


class InferenceBackend(ABC):
    """Abstract inference backend.

    Subclasses must implement:
        - load_model(): Load model weights/session into memory.
        - _run_inference(): Execute raw model inference on prepared inputs.
        - input_spec: Property returning expected input shape and dtype.

    The base class provides:
        - infer(): Batch inference with latency tracking and error handling.
        - warmup(): Pre-run dummy inference to eliminate cold-start spikes.
        - self_test(): Validate backend health before pipeline starts.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        name: str = "unnamed",
    ):
        self.model_path = model_path
        self.device = device
        self.name = name
        self._is_loaded = False
        self._warmup_complete = False

        # Running stats
        self._total_inferences = 0
        self._total_latency_ms = 0.0

    # ── Abstract interface ─────────────────────────────────────────────

    @abstractmethod
    def load_model(self) -> None:
        """Load model into memory. Called once during initialization."""
        ...

    @abstractmethod
    def _run_inference(self, tensors: List[np.ndarray]) -> List[List[np.ndarray]]:
        """Execute raw inference on a list of preprocessed tensors.

        Args:
            tensors: List of input tensors, one per batch element.
                     Each tensor shape must match self.input_spec.

        Returns:
            List of output tensor lists — one list per input.
            Each inner list contains the model's output tensors.
        """
        ...

    @property
    @abstractmethod
    def input_spec(self) -> dict:
        """Expected input specification.

        Returns:
            Dict with keys: 'shape' (tuple), 'dtype' (np.dtype).
            Example: {'shape': (1, 3, 640, 640), 'dtype': np.float32}
        """
        ...

    # ── Public interface ───────────────────────────────────────────────

    def infer(self, inputs: List[InferenceInput]) -> List[InferenceOutput]:
        """Run inference on a batch of inputs with full production instrumentation.

        This method:
            1. Validates backend is loaded.
            2. Extracts tensors from structured inputs.
            3. Times the raw inference call.
            4. Wraps results in InferenceOutput with latency and metadata.
            5. Catches any failure and returns a failed InferenceOutput
               instead of raising — pipeline never crashes from model errors.

        Args:
            inputs: List of InferenceInput objects.

        Returns:
            List of InferenceOutput objects, one per input.
        """
        if not self._is_loaded:
            return [
                self._make_error_output(inp, "Backend not loaded")
                for inp in inputs
            ]

        try:
            tensors = [inp.tensor for inp in inputs]

            with InferenceTimer() as timer:
                raw_results = self._run_inference(tensors)

            latency = timer.elapsed_ms
            per_input_latency = latency / max(len(inputs), 1)

            self._total_inferences += len(inputs)
            self._total_latency_ms += latency

            outputs = []
            for inp, raw in zip(inputs, raw_results):
                outputs.append(
                    InferenceOutput(
                        raw_outputs=raw,
                        latency_ms=per_input_latency,
                        backend_name=self.name,
                        metadata=inp.metadata,
                        success=True,
                    )
                )

            return outputs

        except Exception as e:
            logger.error(f"[{self.name}] Inference failed: {e}", exc_info=True)
            return [
                self._make_error_output(inp, str(e))
                for inp in inputs
            ]

    def warmup(self, runs: int = 3) -> None:
        """Run dummy inferences to eliminate cold-start latency spikes.

        ONNX Runtime compiles the execution graph on first run.
        TensorRT deserializes the plan and allocates CUDA memory.
        Both cause 5-10x latency on the first inference.

        Args:
            runs: Number of warmup iterations. 3 is sufficient for most backends.
        """
        if not self._is_loaded:
            logger.warning(f"[{self.name}] Cannot warmup — model not loaded")
            return

        spec = self.input_spec
        dummy = np.zeros(spec["shape"], dtype=spec["dtype"])
        dummy_input = InferenceInput(tensor=dummy, metadata={"warmup": True})

        logger.info(f"[{self.name}] Warming up with {runs} iterations...")
        for i in range(runs):
            result = self.infer([dummy_input])
            if result and result[0].success:
                logger.debug(
                    f"[{self.name}] Warmup {i + 1}/{runs}: "
                    f"{result[0].latency_ms:.1f}ms"
                )
            else:
                logger.warning(f"[{self.name}] Warmup {i + 1}/{runs} failed")

        self._warmup_complete = True
        logger.info(f"[{self.name}] Warmup complete")

    def self_test(self) -> bool:
        """Validate that the backend can execute inference successfully.

        Called by BackendFactory during initialization. If this fails,
        the factory falls back to the next available backend.

        Returns:
            True if inference succeeded, False otherwise.
        """
        try:
            spec = self.input_spec
            dummy = np.zeros(spec["shape"], dtype=spec["dtype"])
            dummy_input = InferenceInput(tensor=dummy, metadata={"self_test": True})
            result = self.infer([dummy_input])
            passed = bool(result and result[0].success)
            if passed:
                logger.info(f"[{self.name}] Self-test PASSED")
            else:
                logger.warning(f"[{self.name}] Self-test FAILED: output error")
            return passed
        except Exception as e:
            logger.error(f"[{self.name}] Self-test FAILED: {e}")
            return False

    # ── Stats ──────────────────────────────────────────────────────────

    @property
    def avg_latency_ms(self) -> float:
        """Running average latency across all inferences."""
        if self._total_inferences == 0:
            return 0.0
        return self._total_latency_ms / self._total_inferences

    @property
    def stats(self) -> dict:
        """Backend performance statistics."""
        return {
            "name": self.name,
            "device": self.device,
            "total_inferences": self._total_inferences,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "is_loaded": self._is_loaded,
            "warmup_complete": self._warmup_complete,
        }

    # ── Internal helpers ───────────────────────────────────────────────

    def _make_error_output(
        self, inp: InferenceInput, error: str
    ) -> InferenceOutput:
        """Create a failed InferenceOutput without crashing."""
        return InferenceOutput(
            raw_outputs=[],
            latency_ms=0.0,
            backend_name=self.name,
            metadata=inp.metadata,
            success=False,
            error=error,
        )

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} name={self.name!r} "
            f"device={self.device!r} loaded={self._is_loaded}>"
        )
