
import subprocess
import os
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DMS-Runner")

def run_command(cmd):
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        logger.error(f"Command failed with code {result.returncode}")
        return False
    return True

def main():
    print("\n" + "="*50)
    print("DMS PRODUCTION VALIDATION & REPRODUCIBILITY SUITE")
    print("="*50 + "\n")

    # 1. Run Unit Tests
    print("\n[1/3] Running Unit Tests...")
    if not run_command(["python", "-m", "pytest", "tests/", "-v"]):
        print("Warning: Some unit tests failed. Continuing to benchmarks...")

    # 2. Run Benchmarks
    print("\n[2/3] Running Performance & Resilience Benchmarks...")
    if not run_command(["python", "benchmark.py"]):
        print("Error: Benchmark suite failed.")
        sys.exit(1)

    # 3. Generate Reports
    print("\n[3/3] Generating Visual Plots...")
    if not run_command(["python", "plot_benchmarks.py"]):
        print("Error: Plot generation failed.")
        sys.exit(1)

    print("\n" + "="*50)
    print("VALIDATION COMPLETE")
    print("="*50)
    print("Outputs available in:")
    print("  - benchmarks/benchmark_report.json")
    print("  - benchmarks/production_validation_report.md")
    print("  - benchmarks/plots/")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
