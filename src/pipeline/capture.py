"""
Camera capture worker (Producer thread).

Reads frames from a video source (webcam, RTSP, file) and writes them
to the shared FrameBuffer. Runs in a daemon thread so it dies when
the main process exits.

Key Design Decisions:
    1. FPS Throttling: Camera may run at 30 FPS but we only need 10-15.
       Reading and discarding wastes CPU. Instead, we throttle reads to
       target FPS — saves ~50% CPU on USB cameras.
    2. Failure Recovery: If frame read fails (USB disconnect, RTSP timeout),
       we log and retry. We do NOT crash the pipeline. The inference worker
       will simply keep processing the last good frame.
    3. No Frame Copy: We pass the raw OpenCV frame reference to the buffer.
       The buffer overwrites it on next write — no memory accumulation.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Union

import cv2

from .buffer import FrameBuffer

logger = logging.getLogger(__name__)


class CaptureWorker(threading.Thread):
    """Threaded camera capture producer.

    Usage:
        buffer = FrameBuffer()
        capture = CaptureWorker(buffer, source=0, target_fps=15)
        capture.start()
        # ... buffer now receives frames at ~15 FPS
        capture.stop()
    """

    def __init__(
        self,
        buffer: FrameBuffer,
        source: Union[int, str] = 0,
        target_fps: float = 15.0,
    ):
        """Initialize capture worker.

        Args:
            buffer: Shared FrameBuffer to write frames to.
            source: Video source. 0 = default webcam, "rtsp://..." = RTSP,
                    "video.mp4" = file.
            target_fps: Maximum capture rate. Actual FPS may be lower
                        depending on source. Set to camera FPS or lower.
        """
        super().__init__(daemon=True, name="CaptureWorker")
        self.buffer = buffer
        self.source = source
        self.target_fps = target_fps
        self._min_frame_interval = 1.0 / target_fps
        self._running = threading.Event()
        self._running.set()

        # Stats
        self._frames_captured = 0
        self._capture_errors = 0
        self._actual_fps = 0.0
        self._last_fps_time = time.perf_counter()
        self._fps_frame_count = 0

    def run(self) -> None:
        """Main capture loop — runs in daemon thread."""
        cap = self._open_source()
        if cap is None:
            logger.error(f"[Capture] Failed to open source: {self.source}")
            return

        logger.info(
            f"[Capture] Started. Source={self.source}, "
            f"TargetFPS={self.target_fps}"
        )

        last_frame_time = 0.0

        try:
            while self._running.is_set():
                now = time.perf_counter()

                # ── FPS Throttling ─────────────────────────────────────
                elapsed = now - last_frame_time
                if elapsed < self._min_frame_interval:
                    # Sleep for remaining time (avoid busy-wait)
                    time.sleep(self._min_frame_interval - elapsed)
                    continue

                # ── Frame Capture ──────────────────────────────────────
                ret, frame = cap.read()

                if not ret or frame is None:
                    self._capture_errors += 1
                    if self._capture_errors > 30:
                        logger.error(
                            "[Capture] Too many consecutive failures. "
                            "Source may be disconnected."
                        )
                        break
                    logger.debug("[Capture] Frame read failed, retrying...")
                    time.sleep(0.01)
                    continue

                # Reset error counter on success
                self._capture_errors = 0
                last_frame_time = time.perf_counter()

                # ── Write to buffer (overwrites old frame) ─────────────
                self.buffer.update(frame, last_frame_time)
                self._frames_captured += 1

                # ── FPS Calculation ────────────────────────────────────
                self._fps_frame_count += 1
                fps_elapsed = now - self._last_fps_time
                if fps_elapsed >= 1.0:
                    self._actual_fps = self._fps_frame_count / fps_elapsed
                    self._fps_frame_count = 0
                    self._last_fps_time = now

        finally:
            cap.release()
            logger.info(
                f"[Capture] Stopped. Total frames: {self._frames_captured}, "
                f"Errors: {self._capture_errors}"
            )

    def stop(self) -> None:
        """Signal the capture thread to stop."""
        self._running.clear()

    def _open_source(self) -> cv2.VideoCapture | None:
        """Open video source with error handling."""
        try:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                logger.error(f"[Capture] Cannot open source: {self.source}")
                return None

            # Log source properties
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            logger.info(f"[Capture] Source opened: {w}x{h} @ {fps:.1f} FPS")

            return cap
        except Exception as e:
            logger.error(f"[Capture] Error opening source: {e}")
            return None

    @property
    def stats(self) -> dict:
        """Capture performance metrics."""
        return {
            "frames_captured": self._frames_captured,
            "actual_fps": round(self._actual_fps, 1),
            "target_fps": self.target_fps,
            "capture_errors": self._capture_errors,
            "source": str(self.source),
        }
