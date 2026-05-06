"""
Inference worker (Consumer thread).

Pulls the latest frame from FrameBuffer, runs it through the DMS pipeline,
and emits results. Runs in a daemon thread alongside the CaptureWorker.

Key Design Decisions:
    1. Duplicate Prevention: Tracks the last processed frame sequence number.
       If the buffer returns the same sequence, we skip — this prevents
       PERCLOS corruption from counting the same frame twice.
    2. Non-blocking: Uses buffer.get(timeout=0.1) so the thread remains
       responsive to stop signals.
    3. Pipeline Isolation: The worker doesn't know what the pipeline does.
       It just calls pipeline.process(frame, timestamp) and forwards results.
       This makes it reusable for any CV pipeline.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from .buffer import FrameBuffer

logger = logging.getLogger(__name__)


class InferenceWorker(threading.Thread):
    """Threaded inference consumer.

    Continuously pulls frames from the FrameBuffer and processes them
    through the DMS pipeline.

    Usage:
        worker = InferenceWorker(
            buffer=shared_buffer,
            process_fn=pipeline.process,
            on_result=handle_result,
        )
        worker.start()
    """

    def __init__(
        self,
        buffer: FrameBuffer,
        process_fn: Callable,
        on_result: Optional[Callable] = None,
    ):
        """Initialize inference worker.

        Args:
            buffer: Shared FrameBuffer to read frames from.
            process_fn: Pipeline processing function.
                        Signature: process_fn(frame, timestamp) -> dict
            on_result: Optional callback for pipeline results.
                       Called with (result_dict) after each successful inference.
        """
        super().__init__(daemon=True, name="InferenceWorker")
        self.buffer = buffer
        self.process_fn = process_fn
        self.on_result = on_result
        self._running = threading.Event()
        self._running.set()

        # Stats
        self._frames_processed = 0
        self._frames_skipped = 0
        self._last_sequence = -1
        self._process_fps = 0.0
        self._last_fps_time = time.perf_counter()
        self._fps_frame_count = 0
        self._last_latency_ms = 0.0

    def run(self) -> None:
        """Main inference loop — runs in daemon thread."""
        logger.info("[Inference] Worker started")

        try:
            while self._running.is_set():
                # ── Pull latest frame ──────────────────────────────────
                packet = self.buffer.get(timeout=0.1)

                if packet is None:
                    continue

                # ── Duplicate prevention ───────────────────────────────
                if packet.sequence == self._last_sequence:
                    self._frames_skipped += 1
                    continue

                self._last_sequence = packet.sequence

                # ── Process frame ──────────────────────────────────────
                start = time.perf_counter()

                try:
                    result = self.process_fn(packet.frame, packet.timestamp)
                except Exception as e:
                    logger.error(
                        f"[Inference] Pipeline error: {e}", exc_info=True
                    )
                    continue

                elapsed = (time.perf_counter() - start) * 1000
                self._last_latency_ms = elapsed
                self._frames_processed += 1

                # ── FPS Tracking ───────────────────────────────────────
                self._fps_frame_count += 1
                now = time.perf_counter()
                fps_elapsed = now - self._last_fps_time
                if fps_elapsed >= 1.0:
                    self._process_fps = self._fps_frame_count / fps_elapsed
                    self._fps_frame_count = 0
                    self._last_fps_time = now

                # ── Result callback ────────────────────────────────────
                if self.on_result and result is not None:
                    try:
                        self.on_result(result)
                    except Exception as e:
                        logger.warning(f"[Inference] Result callback error: {e}")

        finally:
            logger.info(
                f"[Inference] Worker stopped. "
                f"Processed: {self._frames_processed}, "
                f"Skipped: {self._frames_skipped}"
            )

    def stop(self) -> None:
        """Signal the inference thread to stop."""
        self._running.clear()

    @property
    def stats(self) -> dict:
        """Inference performance metrics."""
        return {
            "frames_processed": self._frames_processed,
            "frames_skipped": self._frames_skipped,
            "process_fps": round(self._process_fps, 1),
            "last_latency_ms": round(self._last_latency_ms, 1),
        }
