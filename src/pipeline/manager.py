"""
StreamManager — the top-level real-time pipeline orchestrator.

This is the entry point for the entire DMS system. It wires together:
    - CaptureWorker (producer)
    - FrameBuffer (shared state)
    - InferenceWorker (consumer)

And provides a clean start/stop lifecycle with comprehensive system metrics.

Usage:
    from src.pipeline.manager import StreamManager

    manager = StreamManager(
        source=0,                    # webcam
        process_fn=pipeline.process, # your DMS logic
        target_fps=15,
    )
    manager.start()

    # ... system runs ...

    print(manager.system_stats)
    manager.stop()
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Union

from .buffer import FrameBuffer
from .capture import CaptureWorker
from .worker import InferenceWorker

logger = logging.getLogger(__name__)


class StreamManager:
    """Orchestrates the real-time capture → inference pipeline.

    Manages the lifecycle of producer and consumer threads,
    provides unified system metrics, and ensures clean shutdown.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        process_fn: Optional[Callable] = None,
        on_result: Optional[Callable] = None,
        target_fps: float = 15.0,
    ):
        """Initialize the stream manager.

        Args:
            source: Video source (0=webcam, path=file, rtsp://=stream).
            process_fn: Frame processing function (frame, timestamp) -> dict.
                        If None, a passthrough function is used (for testing).
            on_result: Optional callback for processed results.
            target_fps: Target capture frame rate.
        """
        self._buffer = FrameBuffer()
        self._process_fn = process_fn or self._passthrough

        self._capture = CaptureWorker(
            buffer=self._buffer,
            source=source,
            target_fps=target_fps,
        )
        self._inference = InferenceWorker(
            buffer=self._buffer,
            process_fn=self._process_fn,
            on_result=on_result,
        )

        self._is_running = False
        self._start_time: Optional[float] = None

    def start(self) -> None:
        """Start the capture and inference threads.

        CaptureWorker starts first to ensure frames are available
        before InferenceWorker begins pulling.
        """
        if self._is_running:
            logger.warning("[StreamManager] Already running")
            return

        logger.info("[StreamManager] Starting pipeline...")
        self._start_time = time.perf_counter()

        self._capture.start()
        # Brief pause to let capture thread acquire first frames
        time.sleep(0.2)
        self._inference.start()

        self._is_running = True
        logger.info("[StreamManager] Pipeline running")

    def stop(self) -> None:
        """Stop all threads and release resources."""
        if not self._is_running:
            return

        logger.info("[StreamManager] Stopping pipeline...")

        self._inference.stop()
        self._capture.stop()

        # Wait for threads to finish (with timeout)
        self._inference.join(timeout=3.0)
        self._capture.join(timeout=3.0)

        self._is_running = False

        # Final metrics report
        stats = self.system_stats
        logger.info(
            f"[StreamManager] Stopped. "
            f"Uptime: {stats['uptime_seconds']:.1f}s, "
            f"Processed: {stats['inference']['frames_processed']}, "
            f"Dropped: {stats['buffer']['frames_dropped']}"
        )

    @property
    def is_running(self) -> bool:
        """Whether the pipeline is currently active."""
        return self._is_running

    @property
    def system_stats(self) -> dict:
        """Comprehensive system performance metrics.

        Returns:
            Dict containing:
                - uptime_seconds: How long the system has been running.
                - capture: CaptureWorker stats (FPS, errors).
                - buffer: FrameBuffer stats (drop rate).
                - inference: InferenceWorker stats (FPS, latency).
        """
        uptime = 0.0
        if self._start_time:
            uptime = time.perf_counter() - self._start_time

        return {
            "uptime_seconds": round(uptime, 1),
            "capture": self._capture.stats,
            "buffer": self._buffer.stats,
            "inference": self._inference.stats,
        }

    @staticmethod
    def _passthrough(frame, timestamp):
        """Default no-op processing function for testing."""
        return {"status": "passthrough", "timestamp": timestamp}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
