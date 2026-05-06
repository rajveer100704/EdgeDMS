"""
YAML-based configuration loader for the DMS system.

All runtime parameters are externalized to dms_config.yaml.
No magic numbers in code — everything is configurable.

This includes:
    - Model paths and backend preferences
    - Pipeline FPS targets and throttling
    - PERCLOS thresholds and window sizes
    - Alert cooldowns and risk weights
    - Logging configuration
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Default configuration (used when no YAML file is provided)
_DEFAULTS: Dict[str, Any] = {
    "system": {
        "log_level": "INFO",
        "structured_logging": False,
    },
    "capture": {
        "source": 0,
        "target_fps": 15.0,
    },
    "models": {
        "face": {
            "path": "models/yolov8n-face.onnx",
            "device": "cpu",
            "backend": "onnx",
            "input_size": [1, 3, 640, 640],
            "warmup_runs": 3,
        },
        "eye": {
            "path": "models/eye_classifier.onnx",
            "device": "cpu",
            "backend": "onnx",
            "input_size": [1, 3, 64, 64],
            "warmup_runs": 3,
        },
        "phone": {
            "path": "models/yolov8n-phone.onnx",
            "device": "cpu",
            "backend": "onnx",
            "input_size": [1, 3, 416, 416],
            "warmup_runs": 3,
        },
    },
    "dms": {
        "perclos": {
            "window_seconds": 30,
            "threshold": 0.40,
            "ema_alpha": 0.2,
        },
        "microsleep": {
            "min_duration_sec": 1.5,
        },
        "head_pose": {
            "yaw_threshold_deg": 30.0,
            "sustained_seconds": 2.0,
            "min_face_confidence": 0.5,
        },
        "phone": {
            "sustained_seconds": 1.0,
        },
    },
    "alerts": {
        "cooldown_seconds": 5.0,
        "risk_weights": {
            "drowsy": 2.0,
            "distracted": 1.5,
            "phone": 1.0,
        },
        "risk_threshold": 3.0,
    },
    "driver_selection": {
        "method": "largest_central",
        "center_weight": 0.5,
    },
}


@dataclass
class DMSConfig:
    """Typed configuration container for the DMS system.

    Loaded from YAML file or defaults. Provides dot-notation access
    and type-safe getters for all pipeline parameters.
    """

    _data: Dict[str, Any] = field(default_factory=lambda: dict(_DEFAULTS))

    @classmethod
    def from_yaml(cls, path: str) -> "DMSConfig":
        """Load configuration from a YAML file.

        Merges with defaults — you only need to specify overrides.

        Args:
            path: Path to YAML configuration file.

        Returns:
            Populated DMSConfig instance.
        """
        try:
            import yaml
        except ImportError:
            logger.warning(
                "PyYAML not installed. Using defaults. "
                "Install with: pip install pyyaml"
            )
            return cls()

        if not os.path.exists(path):
            logger.warning(f"Config file not found: {path}. Using defaults.")
            return cls()

        with open(path, "r") as f:
            user_config = yaml.safe_load(f) or {}

        merged = cls._deep_merge(_DEFAULTS, user_config)
        config = cls(_data=merged)
        logger.info(f"Configuration loaded from {path}")
        return config

    @classmethod
    def defaults(cls) -> "DMSConfig":
        """Create configuration with all defaults."""
        return cls()

    def get(self, *keys: str, default: Any = None) -> Any:
        """Get a nested configuration value using dot-style key path.

        Args:
            *keys: Sequence of keys to traverse. e.g., get("dms", "perclos", "threshold")
            default: Default value if key path doesn't exist.

        Returns:
            Configuration value or default.
        """
        current = self._data
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    @property
    def capture_source(self) -> int | str:
        return self.get("capture", "source", default=0)

    @property
    def capture_fps(self) -> float:
        return self.get("capture", "target_fps", default=15.0)

    @property
    def perclos_threshold(self) -> float:
        return self.get("dms", "perclos", "threshold", default=0.40)

    @property
    def perclos_window(self) -> int:
        return self.get("dms", "perclos", "window_seconds", default=30)

    @property
    def ema_alpha(self) -> float:
        return self.get("dms", "perclos", "ema_alpha", default=0.2)

    @property
    def alert_cooldown(self) -> float:
        return self.get("alerts", "cooldown_seconds", default=5.0)

    @property
    def risk_threshold(self) -> float:
        return self.get("alerts", "risk_threshold", default=3.0)

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """Deep merge override into base. Override values take precedence."""
        result = base.copy()
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = DMSConfig._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
