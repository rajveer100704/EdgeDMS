"""
DMS System Entry Point.

Wires together the full pipeline and starts the real-time system.

Usage:
    # Webcam mode (default)
    python -m src.main

    # Video file mode
    python -m src.main --source data/sample_video.mp4

    # With custom config
    python -m src.main --config configs/dms_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

import cv2
import numpy as np

from src.pipeline.dms_pipeline import DMSPipeline
from src.pipeline.manager import StreamManager
from src.utils.config import DMSConfig
from src.utils.logger import setup_logging
from src.utils.viz import draw_overlay

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="DMS — Driver Monitoring System")
    parser.add_argument(
        "--source",
        default=0,
        help="Video source: 0 for webcam, or path to video file",
    )
    parser.add_argument(
        "--config",
        default="configs/dms_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        default=True,
        help="Show live video with overlay",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────
    setup_logging(level=args.log_level)
    logger.info("=" * 60)
    logger.info("  DMS — Driver Monitoring System")
    logger.info("=" * 60)

    # Parse source
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    # Load config
    config = DMSConfig.from_yaml(args.config)

    # ── Build Pipeline ─────────────────────────────────────────────
    logger.info("[Main] Building DMS pipeline...")
    pipeline = DMSPipeline.from_config(config)

    logger.info("[Main] Initializing models...")
    pipeline.initialize()

    # ── Display state ──────────────────────────────────────────────
    latest_result = {"data": None}

    def on_result(result):
        """Callback from InferenceWorker — stores latest result."""
        latest_result["data"] = result

    # ── Stream Manager ─────────────────────────────────────────────
    manager = StreamManager(
        source=source,
        process_fn=pipeline.process,
        on_result=on_result,
        target_fps=config.capture_fps,
    )

    # ── Signal handling for clean shutdown ──────────────────────────
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        logger.info("[Main] Shutdown signal received")
        running = False

    signal.signal(signal.SIGINT, signal_handler)

    # ── Start ──────────────────────────────────────────────────────
    logger.info("[Main] Starting real-time pipeline...")
    manager.start()

    try:
        while running:
            result = latest_result["data"]

            if args.display and result is not None:
                # Get latest frame for display
                packet = manager._buffer.get(timeout=0.1)
                if packet is not None and packet.frame is not None:
                    display_frame = packet.frame.copy()

                    # Draw overlay
                    face_bbox = None
                    if result.driver_face is not None:
                        face_bbox = result.driver_face.bbox_xywh()

                    display_frame = draw_overlay(
                        display_frame,
                        state=result.driver_state,
                        risk_level=result.risk_level,
                        risk_score=result.risk_score,
                        fps=manager._inference.stats.get("process_fps", 0),
                        latency_ms=result.total_latency_ms,
                        face_bbox=face_bbox,
                        alerts=[a.to_dict() for a in result.alerts] if result.alerts else None,
                    )

                    cv2.imshow("DMS — Driver Monitoring System", display_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:  # q or ESC
                        break
                    elif key == ord("s"):
                        # Print session summary
                        summary = pipeline.session_summary
                        logger.info(f"[Main] Session Summary: {summary}")
            else:
                time.sleep(0.033)  # ~30Hz poll rate

    finally:
        logger.info("[Main] Shutting down...")
        manager.stop()
        cv2.destroyAllWindows()

        # Print final stats
        stats = manager.system_stats
        logger.info(f"[Main] Final System Stats: {stats}")

        summary = pipeline.session_summary
        logger.info(f"[Main] Session Summary:")
        logger.info(f"  Frames: {summary['frames_processed']}")
        logger.info(f"  Alerts: {len(summary['alerts'])}")
        logger.info(f"  Metrics: {summary['metrics']}")


if __name__ == "__main__":
    main()
