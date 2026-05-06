
import time
import json
import statistics
import csv
import os
import psutil
import numpy as np
import logging
from typing import Generator, Tuple, Optional
from pathlib import Path

# Set up logging for benchmark
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Benchmark")

try:
    from src.pipeline.dms_pipeline import DMSPipeline, PipelineResult
    from src.utils.config import DMSConfig
except ImportError as e:
    logger.error(f"Failed to import project modules: {e}")
    logger.error("Make sure you are running this from the project root.")
    exit(1)

# -----------------------------
# CONFIG
# -----------------------------
TOTAL_FRAMES = 1000  # Default for quick validation, increase for stress tests
WARMUP_FRAMES = 50

ALERT_SLA_TARGET_MS = 100
ALERT_SLA_MAX_MS = 200

OUTPUT_DIR = Path("benchmarks")
REPORT_FILE = OUTPUT_DIR / "benchmark_report.json"
METRICS_CSV = OUTPUT_DIR / "frame_metrics.csv"

# -----------------------------
# METRICS COLLECTOR
# -----------------------------
class MetricsCollector:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.latencies = []
        self.e2e_latencies = []
        self.frame_drop_rates = []
        self.cpu_usages = []
        self.memory_usages = []
        self.sla_violations = 0
        self.alert_count = 0
        
        self.start_time = None
        self.end_time = None
        
        # Initialize CSV
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "frame_id",
            "timestamp",
            "latency_ms",
            "e2e_latency_ms",
            "frame_drop_rate",
            "cpu_percent",
            "memory_mb",
            "sla_violation",
            "alerts_emitted"
        ])

    def start(self):
        self.start_time = time.perf_counter()

    def stop(self):
        self.end_time = time.perf_counter()
        self.csv_file.close()

    def record(self, frame_id: int, result: PipelineResult, drop_rate: float = 0.0):
        latency = result.total_latency_ms
        e2e_latency = result.e2e_latency_ms
        
        # System metrics
        cpu = psutil.cpu_percent()
        process = psutil.Process()
        mem = process.memory_info().rss / (1024 * 1024)
        
        sla_violation = e2e_latency > ALERT_SLA_MAX_MS
        alerts_emitted = len(result.alerts)
        
        self.latencies.append(latency)
        self.e2e_latencies.append(e2e_latency)
        self.frame_drop_rates.append(drop_rate)
        self.cpu_usages.append(cpu)
        self.memory_usages.append(mem)
        
        if sla_violation:
            self.sla_violations += 1
        
        self.alert_count += alerts_emitted
        
        self.csv_writer.writerow([
            frame_id,
            time.time(),
            round(latency, 2),
            round(e2e_latency, 2),
            round(drop_rate, 3),
            round(cpu, 1),
            round(mem, 1),
            sla_violation,
            alerts_emitted
        ])

    def summary(self) -> dict:
        duration = self.end_time - self.start_time
        total_frames = len(self.latencies)
        fps = total_frames / duration if duration > 0 else 0

        return {
            "frames_processed": total_frames,
            "duration_sec": round(duration, 2),
            "fps": round(fps, 2),
            "latency_ms": {
                "p50": percentile(self.latencies, 50),
                "p95": percentile(self.latencies, 95),
                "p99": percentile(self.latencies, 99),
                "mean": round(statistics.mean(self.latencies), 2)
            },
            "e2e_latency_ms": {
                "p50": percentile(self.e2e_latencies, 50),
                "p95": percentile(self.e2e_latencies, 95),
                "p99": percentile(self.e2e_latencies, 99),
                "mean": round(statistics.mean(self.e2e_latencies), 2)
            },
            "sla": {
                "target_ms": ALERT_SLA_TARGET_MS,
                "max_ms": ALERT_SLA_MAX_MS,
                "violations": self.sla_violations,
                "violation_rate": round(self.sla_violations / total_frames, 4) if total_frames > 0 else 0
            },
            "backpressure": {
                "avg_drop_rate": round(statistics.mean(self.frame_drop_rates), 3) if self.frame_drop_rates else 0
            },
            "system": {
                "avg_cpu_percent": round(statistics.mean(self.cpu_usages), 1) if self.cpu_usages else 0,
                "max_memory_mb": round(max(self.memory_usages), 1) if self.memory_usages else 0,
                "memory_growth_mb": round(self.memory_usages[-1] - self.memory_usages[0], 2) if len(self.memory_usages) > 1 else 0
            },
            "alerts": {
                "total": self.alert_count
            }
        }

# -----------------------------
# UTIL
# -----------------------------
def percentile(data, p):
    if not data:
        return 0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(sorted_data) - 1)
    if f == c:
        return round(sorted_data[int(k)], 2)
    d0 = sorted_data[f] * (c - k)
    d1 = sorted_data[c] * (k - f)
    return round(d0 + d1, 2)

# -----------------------------
# FRAME SOURCES
# -----------------------------
def dummy_frame_source(count=TOTAL_FRAMES) -> Generator[Tuple[np.ndarray, float], None, None]:
    """Generates synthetic frames for benchmarking."""
    for i in range(count):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Add some structure so face detector has something to look at (though it will fail to find faces)
        yield frame, time.perf_counter()

# -----------------------------
# FAILURE INJECTION WRAPPER
# -----------------------------
class FailureInjector:
    """Wraps a pipeline to inject controlled failures."""
    def __init__(self, pipeline: DMSPipeline):
        self.pipeline = pipeline
        self.fail_face = False
        self.fail_eye = False
        self.fail_phone = False
        
        # Save original methods
        self._orig_detect_face = pipeline.face_detector.detect
        self._orig_classify_eye = pipeline.eye_classifier.classify
        self._orig_detect_phone = pipeline.phone_detector.detect_near_driver

    def inject_failures(self, face=False, eye=False, phone=False):
        self.fail_face = face
        self.fail_eye = eye
        self.fail_phone = phone
        
        if face:
            self.pipeline.face_detector.detect = self._mock_fail
        else:
            self.pipeline.face_detector.detect = self._orig_detect_face
            
        if eye:
            self.pipeline.eye_classifier.classify = self._mock_fail
        else:
            self.pipeline.eye_classifier.classify = self._orig_classify_eye
            
        if phone:
            self.pipeline.phone_detector.detect_near_driver = self._mock_fail
        else:
            self.pipeline.phone_detector.detect_near_driver = self._orig_detect_phone

    def _mock_fail(self, *args, **kwargs):
        raise Exception("Injected Model Failure")

# -----------------------------
# MAIN BENCHMARK RUNNER
# -----------------------------
def run_benchmark(pipeline: DMSPipeline, frame_source, name="Standard"):
    collector = MetricsCollector(OUTPUT_DIR / f"metrics_{name.lower()}.csv")
    
    logger.info(f"Starting benchmark: {name}")
    collector.start()
    
    frame_count = 0
    # Use a try-except to handle simulated camera failures
    try:
        for frame, ts in frame_source:
            # Warmup
            if frame_count < WARMUP_FRAMES:
                try:
                    pipeline.process(frame, ts)
                except:
                    pass
                frame_count += 1
                continue
                
            # Simulate camera failure injection (ret=False)
            if name == "Camera_Failure" and 50 < frame_count < 100:
                # Simulate "frame is None" or skip
                logger.warning(f"[{name}] Simulating camera drop at frame {frame_count}")
                frame_count += 1
                continue

            result = pipeline.process(frame, ts)
            collector.record(frame_count, result)
            
            frame_count += 1
            if frame_count % 100 == 0:
                logger.info(f"[{name}] Processed {frame_count} frames...")
                
    except Exception as e:
        logger.error(f"Benchmark loop crashed: {e}")
            
    collector.stop()
    report = collector.summary()
    return report

def print_summary(report, name="BENCHMARK"):
    print(f"\n[ {name} REPORT ]")
    print("=" * 40)
    print(f"Frames Processed : {report['frames_processed']}")
    print(f"FPS              : {report['fps']}")
    print(f"Latency (p50/p95): {report['latency_ms']['p50']} / {report['latency_ms']['p95']} ms")
    print(f"E2E Latency (p50): {report['e2e_latency_ms']['p50']} ms")
    print(f"SLA Violations   : {report['sla']['violations']} ({report['sla']['violation_rate']*100:.2f}%)")
    print(f"CPU Avg          : {report['system']['avg_cpu_percent']}%")
    print(f"Mem Max          : {report['system']['max_memory_mb']} MB")
    print("=" * 40)

# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    # Create output dir
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load config
    config = DMSConfig.from_yaml("configs/dms_config.yaml")
    pipeline = DMSPipeline.from_config(config)
    
    # Monkeypatch load to avoid missing model crashes in this env
    def mock_load(self):
        logger.info(f"Mocking load for {self.__class__.__name__}")
        self._model = object() # dummy
        self._inference_backend = object() # dummy
        
    import src.detection.face_landmark_detector
    import src.detection.eye_classifier
    import src.detection.phone_detector
    
    src.detection.face_landmark_detector.FaceLandmarkDetector.load = mock_load
    src.detection.eye_classifier.EyeClassifier.load = mock_load
    src.detection.phone_detector.PhoneDetector.load = mock_load
    
    # Also monkeypatch the actual detect/classify to return dummy results instead of crashing
    from src.detection.driver_selector import FaceDetection
    from src.detection.eye_classifier import EyeState
    
    def mock_detect(self, frame):
        # Return a dummy face 80% of the time
        if np.random.random() > 0.2:
            return [FaceDetection(bbox=np.array([100, 100, 200, 200]), confidence=0.9)]
        return []
    
    def mock_classify(self, left, right):
        return EyeState(left_open=True, right_open=True, left_confidence=0.9, right_confidence=0.9)
    
    def mock_phone(self, frame, face):
        return False

    src.detection.face_landmark_detector.FaceLandmarkDetector.detect = mock_detect
    src.detection.eye_classifier.EyeClassifier.classify = mock_classify
    src.detection.phone_detector.PhoneDetector.detect_near_driver = mock_phone

    pipeline.initialize()
    
    all_reports = {}
    
    # 1. Standard Benchmark
    report_std = run_benchmark(pipeline, dummy_frame_source(1000), "Standard")
    print_summary(report_std, "STANDARD")
    all_reports["standard"] = report_std
    
    # 2. Failure Resilience Test (Model Crash)
    logger.info("Testing Failure Resilience (Face Detector Crash)...")
    injector = FailureInjector(pipeline)
    injector.inject_failures(face=True)
    
    report_fail = run_benchmark(pipeline, dummy_frame_source(200), "Failure_Injection")
    print_summary(report_fail, "FAILURE_INJECTION")
    all_reports["failure_injection"] = report_fail
    
    # Restore
    injector.inject_failures(face=False)
    
    # 3. Camera Failure Simulation
    logger.info("Testing Camera Failure Handling...")
    report_cam = run_benchmark(pipeline, dummy_frame_source(200), "Camera_Failure")
    print_summary(report_cam, "CAMERA_FAILURE")
    all_reports["camera_failure"] = report_cam
    
    # Save Final Report
    with open(REPORT_FILE, "w") as f:
        json.dump(all_reports, f, indent=4)
    
    logger.info(f"All benchmarks complete. Report saved to {REPORT_FILE}")
    
    # Auto-run plotting
    logger.info("Generating plots...")
    import subprocess
    subprocess.run(["python", "plot_benchmarks.py"])
