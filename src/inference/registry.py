"""
Multi-model registry for the DMS pipeline.

The system runs three models simultaneously:
    - Face detector (YOLOv8-Face)
    - Eye classifier (MobileNet/EfficientNet)
    - Phone detector (YOLOv8)

Each model may use a different backend (ONNX for eyes, TRT for face).
The registry manages all of them through a single interface, so the
pipeline code does:

    face_result = registry.infer("face", face_input)
    eye_result  = registry.infer("eye", eye_input)

Instead of managing three separate backend objects.
"""

from __future__ import annotations

import logging
from typing import Dict, List

from .base import InferenceBackend
from .factory import BackendFactory, ModelConfig
from .types import InferenceInput, InferenceOutput

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Manages multiple inference backends for the DMS pipeline.

    Usage:
        registry = ModelRegistry()
        registry.register_from_config("face", face_config)
        registry.register_from_config("eye", eye_config)

        result = registry.infer("face", [face_input])
    """

    def __init__(self):
        self._backends: Dict[str, InferenceBackend] = {}

    def register(self, name: str, backend: InferenceBackend) -> None:
        """Register a pre-built backend under a name."""
        self._backends[name] = backend
        logger.info(f"[Registry] Registered '{name}' → {backend}")

    def register_from_config(self, name: str, config: ModelConfig) -> None:
        """Create a backend from config and register it.

        Uses BackendFactory for health-checked initialization.
        """
        backend = BackendFactory.create(config)
        self.register(name, backend)

    def infer(
        self, name: str, inputs: List[InferenceInput]
    ) -> List[InferenceOutput]:
        """Run inference on a named model.

        Args:
            name: Registered model name ("face", "eye", "phone").
            inputs: List of InferenceInput objects.

        Returns:
            List of InferenceOutput objects.

        Raises:
            KeyError: If model name is not registered.
        """
        if name not in self._backends:
            raise KeyError(
                f"Model '{name}' not registered. "
                f"Available: {list(self._backends.keys())}"
            )
        return self._backends[name].infer(inputs)

    def get(self, name: str) -> InferenceBackend:
        """Get a backend by name for direct access."""
        return self._backends[name]

    @property
    def stats(self) -> Dict[str, dict]:
        """Performance stats for all registered backends."""
        return {name: b.stats for name, b in self._backends.items()}

    @property
    def model_names(self) -> List[str]:
        """List of registered model names."""
        return list(self._backends.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._backends

    def __repr__(self) -> str:
        models = ", ".join(
            f"{n}={b.name}" for n, b in self._backends.items()
        )
        return f"<ModelRegistry [{models}]>"
