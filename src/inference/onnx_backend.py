"""
ONNX Runtime inference backend — the primary production backend.

This is the workhorse of the system. On a laptop CPU, ONNX Runtime with
graph optimizations and proper thread configuration is the fastest option
available. TensorRT is a stretch goal; this is what actually ships.

Production Configuration:
    - Graph optimization level: ORT_ENABLE_ALL (fuses operations, eliminates
      redundant nodes — free 10-20% speedup).
    - Inter-op threads: Number of parallel execution graphs (usually 1 for
      single-model inference).
    - Intra-op threads: Parallelism within a single operator (set to
      physical core count, NOT logical — hyperthreading hurts here).
    - Memory pattern: Enables memory reuse between operators.

Why CPUExecutionProvider first:
    - Deterministic behavior (no CUDA driver version issues).
    - No GPU memory management overhead.
    - Sufficient for 10-15 FPS at 320-416 input size.
    - CUDAExecutionProvider can be added later without code changes.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np

from .base import InferenceBackend

logger = logging.getLogger(__name__)


class ONNXBackend(InferenceBackend):
    """ONNX Runtime CPU/GPU inference backend.

    Features:
        - Automatic execution provider selection (CUDA → CPU fallback).
        - Graph optimization for production throughput.
        - Thread configuration tuned for real-time inference.
        - Multi-output model support (e.g., YOLO detection heads).
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        name: str = "onnx",
        num_threads: Optional[int] = None,
    ):
        super().__init__(model_path=model_path, device=device, name=name)
        self.num_threads = num_threads or self._get_optimal_threads()
        self._session = None
        self._input_name: str = ""
        self._input_shape: tuple = ()
        self._input_dtype: np.dtype = np.float32
        self._output_names: List[str] = []

    def load_model(self) -> None:
        """Load ONNX model with production-optimized session configuration."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime is required. Install with: "
                "pip install onnxruntime  (or onnxruntime-gpu for CUDA)"
            )

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        # ── Session options ────────────────────────────────────────────
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1  # Single model, no parallelism needed
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        opts.log_severity_level = 3  # ERROR only — suppress ONNX spam

        # ── Execution provider selection ───────────────────────────────
        providers = self._select_providers()

        logger.info(
            f"[{self.name}] Loading ONNX model: {self.model_path} "
            f"(providers={providers}, threads={self.num_threads})"
        )

        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=providers,
        )

        # ── Extract I/O metadata ──────────────────────────────────────
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        self._input_shape = tuple(
            d if isinstance(d, int) else 1 for d in input_meta.shape
        )
        self._input_dtype = self._onnx_type_to_numpy(input_meta.type)
        self._output_names = [o.name for o in self._session.get_outputs()]

        self._is_loaded = True
        logger.info(
            f"[{self.name}] Loaded successfully. "
            f"Input: {self._input_name} {self._input_shape} "
            f"Outputs: {self._output_names}"
        )

    def _run_inference(self, tensors: List[np.ndarray]) -> List[List[np.ndarray]]:
        """Execute ONNX inference on prepared tensors.

        For single-input models (our case), each tensor is run independently.
        Batching is handled at the tensor level — if the model accepts
        batch dim, the caller should stack tensors before calling.
        """
        results = []
        for tensor in tensors:
            # Ensure correct dtype (silent cast if needed)
            if tensor.dtype != self._input_dtype:
                tensor = tensor.astype(self._input_dtype)

            outputs = self._session.run(
                self._output_names,
                {self._input_name: tensor},
            )
            results.append(outputs)

        return results

    @property
    def input_spec(self) -> dict:
        """Expected input tensor specification."""
        return {
            "shape": self._input_shape,
            "dtype": self._input_dtype,
        }

    # ── Private helpers ────────────────────────────────────────────────

    def _select_providers(self) -> list:
        """Select execution providers with CUDA → CPU fallback."""
        import onnxruntime as ort

        available = ort.get_available_providers()

        if self.device == "cuda" and "CUDAExecutionProvider" in available:
            logger.info(f"[{self.name}] Using CUDA execution provider")
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        if self.device == "cuda":
            logger.warning(
                f"[{self.name}] CUDA requested but not available. "
                f"Falling back to CPU."
            )

        return ["CPUExecutionProvider"]

    @staticmethod
    def _get_optimal_threads() -> int:
        """Determine optimal thread count for CPU inference.

        Uses physical cores, not logical cores. Hyperthreading hurts
        ONNX Runtime performance due to cache contention.
        """
        try:
            import psutil
            physical = psutil.cpu_count(logical=False)
            if physical:
                return max(1, physical)
        except ImportError:
            pass

        logical = os.cpu_count() or 4
        # Rough estimate: physical ≈ logical / 2
        return max(1, logical // 2)

    @staticmethod
    def _onnx_type_to_numpy(onnx_type: str) -> np.dtype:
        """Convert ONNX type string to numpy dtype."""
        type_map = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(double)": np.float64,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
            "tensor(uint8)": np.uint8,
        }
        return type_map.get(onnx_type, np.float32)
