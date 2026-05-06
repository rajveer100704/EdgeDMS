"""
Thread-safe latest-frame buffer for lossy real-time pipelines.

This is NOT a queue. It's a single-slot buffer that always holds
the most recent frame. When a new frame arrives, the old one is
silently overwritten — no memory accumulation, no lag.

Why not use queue.Queue?
    - Queue preserves order and guarantees delivery.
    - We don't want either. We want FRESHNESS.
    - A queue with maxsize=1 still blocks the producer on put().
    - Our buffer never blocks — it overwrites.

Memory Safety:
    - Uses threading.Lock (not RLock) for minimal overhead.
    - Frame reference is swapped atomically — no partial reads.
    - Timestamp tracking prevents duplicate processing.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class FramePacket:
    """Immutable frame container with metadata.

    Attributes:
        frame: Raw BGR frame from camera (numpy array).
        timestamp: Capture time (time.perf_counter for precision).
        sequence: Monotonic frame counter for duplication detection.
        source_fps: Estimated camera FPS at capture time.
    """

    frame: np.ndarray
    timestamp: float
    sequence: int
    source_fps: float = 0.0


class FrameBuffer:
    """Thread-safe single-slot buffer holding the latest frame.

    Producer (CaptureWorker) calls update() at camera FPS.
    Consumer (InferenceWorker) calls get() at inference speed.

    The consumer is always slower — that's by design.
    Frames between consumer reads are silently dropped.

    Usage:
        buffer = FrameBuffer()

        # Producer thread
        buffer.update(frame, timestamp)

        # Consumer thread
        packet = buffer.get()
        if packet and packet.sequence != last_seq:
            process(packet)
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._packet: Optional[FramePacket] = None
        self._event = threading.Event()

        # Metrics
        self._frames_written = 0
        self._frames_read = 0

    def update(self, frame: np.ndarray, timestamp: Optional[float] = None) -> None:
        """Write a new frame, overwriting any unread frame.

        This method NEVER blocks. If the consumer hasn't read the
        previous frame, it's silently dropped.

        Args:
            frame: Raw BGR frame (numpy array, NOT copied — zero overhead).
            timestamp: Capture timestamp. Defaults to perf_counter.
        """
        ts = timestamp or time.perf_counter()
        with self._lock:
            self._frames_written += 1
            self._packet = FramePacket(
                frame=frame,
                timestamp=ts,
                sequence=self._frames_written,
            )
        self._event.set()

    def get(self, timeout: float = 0.1) -> Optional[FramePacket]:
        """Read the latest frame.

        Waits up to `timeout` seconds for a new frame. Returns None
        if no frame is available (camera not started or disconnected).

        Args:
            timeout: Maximum wait time in seconds. Keep small (0.05-0.1)
                     to maintain responsiveness.

        Returns:
            FramePacket or None if no frame available.
        """
        if not self._event.wait(timeout=timeout):
            return None

        with self._lock:
            packet = self._packet
            if packet is not None:
                self._frames_read += 1
            self._event.clear()
            return packet

    @property
    def frames_dropped(self) -> int:
        """Number of frames written but never read (silently dropped)."""
        return max(0, self._frames_written - self._frames_read)

    @property
    def drop_rate(self) -> float:
        """Fraction of frames dropped (0.0 = no drops, 1.0 = all dropped)."""
        if self._frames_written == 0:
            return 0.0
        return self.frames_dropped / self._frames_written

    @property
    def stats(self) -> dict:
        """Buffer performance metrics."""
        return {
            "frames_written": self._frames_written,
            "frames_read": self._frames_read,
            "frames_dropped": self.frames_dropped,
            "drop_rate": round(self.drop_rate, 3),
        }
