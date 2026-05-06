"""
Event bridge — connects the DMS pipeline to the FastAPI backend.

The pipeline runs in a separate thread. This bridge:
    1. Receives PipelineResult from the inference worker.
    2. Serializes it to a DMSEvent.
    3. Posts it to the FastAPI /events endpoint.

This keeps the pipeline and backend completely decoupled:
    - Pipeline doesn't know about FastAPI.
    - Backend doesn't know about OpenCV.
    - Bridge is the only integration point.
"""

from __future__ import annotations

import logging
import threading
import time
from queue import Queue, Empty
from typing import Optional

import requests

from src.pipeline.dms_pipeline import PipelineResult

logger = logging.getLogger(__name__)


class EventBridge:
    """Posts DMS pipeline results to the FastAPI backend.

    Uses a background thread and queue to avoid blocking
    the inference pipeline on HTTP latency.
    """

    def __init__(
        self,
        api_url: str = "http://localhost:8000",
        batch_interval: float = 0.1,
        max_queue_size: int = 100,
    ):
        self.api_url = api_url
        self.batch_interval = batch_interval
        self._queue: Queue = Queue(maxsize=max_queue_size)
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._session = requests.Session()
        self._dropped_count = 0

    def start(self) -> None:
        """Start the event bridge background thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._worker, daemon=True, name="event-bridge"
        )
        self._thread.start()
        logger.info(f"[EventBridge] Started → {self.api_url}")

    def stop(self) -> None:
        """Stop the event bridge."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self._session.close()
        logger.info(
            f"[EventBridge] Stopped. Dropped {self._dropped_count} events."
        )

    def submit(self, result: PipelineResult) -> None:
        """Submit a pipeline result for async transmission.

        If the queue is full, the event is dropped (lossy by design).
        """
        try:
            data = result.to_dict()
            self._queue.put_nowait(data)
        except Exception:
            self._dropped_count += 1

    def _worker(self) -> None:
        """Background worker that drains the queue and posts events."""
        endpoint = f"{self.api_url}/events"

        while self._running:
            try:
                event = self._queue.get(timeout=self.batch_interval)
                self._post_event(endpoint, event)
            except Empty:
                continue
            except Exception as e:
                logger.debug(f"[EventBridge] Worker error: {e}")
                time.sleep(0.5)

    def _post_event(self, endpoint: str, event: dict) -> None:
        """Post a single event to the API."""
        try:
            resp = self._session.post(
                endpoint,
                json=event,
                timeout=2,
            )
            if resp.status_code != 201:
                logger.debug(
                    f"[EventBridge] API returned {resp.status_code}"
                )
        except requests.ConnectionError:
            pass  # Backend not running — silent drop
        except Exception as e:
            logger.debug(f"[EventBridge] Post failed: {e}")
