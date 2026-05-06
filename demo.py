
"""
DMS — Interactive Demo Script.

This script runs the full DMS pipeline using mock detectors and synthetic data.
It allows you to record a demo video of the system's behavior, alerting logic,
and real-time overlay without needing a physical camera or model files.

Controls:
    - Press 'd' to toggle Drowsiness simulation (eyes closed).
    - Press 'p' to toggle Phone usage simulation.
    - Press 'n' to toggle No-Face simulation (occlusion).
    - Press 's' to toggle Stress Mode (artificial latency).
    - Press 'q' to Quit.
"""

import time
import cv2
import numpy as np
import logging
from typing import Optional

from src.pipeline.dms_pipeline import DMSPipeline, PipelineResult
from src.utils.config import DMSConfig
from src.utils.viz import draw_overlay
from src.detection.driver_selector import FaceDetection
from src.detection.eye_classifier import EyeState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Demo")

class DemoState:
    def __init__(self):
        self.drowsy = False
        self.phone = False
        self.no_face = False
        self.stress = False

def run_demo():
    print(__doc__)
    
    state = DemoState()
    config = DMSConfig.defaults()
    pipeline = DMSPipeline.from_config(config)
    
    # Mocking detectors
    def mock_detect(frame):
        if state.no_face:
            return []
        return [FaceDetection(bbox=np.array([160, 120, 480, 360]), confidence=0.9)]
    
    def mock_classify(left, right):
        return EyeState(
            left_open=not state.drowsy, 
            right_open=not state.drowsy, 
            left_confidence=0.9, 
            right_confidence=0.9
        )
    
    def mock_phone(frame, face):
        return state.phone

    # Monkeypatch
    pipeline.face_detector.detect = mock_detect
    pipeline.eye_classifier.classify = mock_classify
    pipeline.phone_detector.detect_near_driver = mock_phone
    pipeline.initialize()

    # Create synthetic frame
    base_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add a "windshield" look
    cv2.rectangle(base_frame, (50, 50), (590, 350), (40, 40, 40), -1)
    
    cv2.namedWindow("DMS Demo")
    
    frame_count = 0
    while True:
        start_time = time.perf_counter()
        
        # Simulate stress (latency)
        if state.stress:
            time.sleep(0.1) # Drop to ~10 FPS

        # Process
        ts = time.time()
        result = pipeline.process(base_frame, ts)
        
        # Visualize
        display_frame = base_frame.copy()
        
        face_bbox = None
        if result.driver_face is not None:
            face_bbox = result.driver_face.bbox_xywh()
            # Draw a simple box where the "face" would be
            cv2.rectangle(display_frame, (160, 120), (480, 360), (100, 255, 100), 2)
            
        display_frame = draw_overlay(
            display_frame,
            state=result.driver_state,
            risk_level=result.risk_level,
            risk_score=result.risk_score,
            fps=1.0 / (time.perf_counter() - start_time),
            latency_ms=result.total_latency_ms,
            face_bbox=face_bbox,
            alerts=[a.to_dict() for a in result.alerts] if result.alerts else None,
        )
        
        # Add control status to bottom
        status_text = f"Drowsy: {state.drowsy} | Phone: {state.phone} | NoFace: {state.no_face} | Stress: {state.stress}"
        cv2.putText(display_frame, status_text, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("DMS Demo", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('d'): state.drowsy = not state.drowsy
        elif key == ord('p'): state.phone = not state.phone
        elif key == ord('n'): state.no_face = not state.no_face
        elif key == ord('s'): state.stress = not state.stress
        
        frame_count += 1

    cv2.destroyAllWindows()
    logger.info("Demo complete.")

if __name__ == "__main__":
    run_demo()
