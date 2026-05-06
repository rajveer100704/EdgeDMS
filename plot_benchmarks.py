
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Plotter")

BENCHMARK_DIR = Path("benchmarks")
PLOT_DIR = BENCHMARK_DIR / "plots"

def generate_plots(csv_file: Path, prefix: str):
    if not csv_file.exists():
        logger.warning(f"CSV file not found: {csv_file}")
        return

    logger.info(f"Generating plots for {csv_file}...")
    df = pd.read_csv(csv_file)
    
    current_plot_dir = PLOT_DIR / prefix
    current_plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Latency Curve
    plt.figure(figsize=(12, 6))
    plt.plot(df["latency_ms"], label="Process Latency", alpha=0.6)
    plt.plot(df["e2e_latency_ms"], label="E2E Latency", alpha=0.8)
    # Rolling average for professional look
    if len(df) > 50:
        plt.plot(df["e2e_latency_ms"].rolling(50).mean(), label="E2E Rolling Avg", color='red', linewidth=2)
    
    plt.axhline(y=200, color='r', linestyle='--', label="SLA Max (200ms)")
    plt.axhline(y=100, color='orange', linestyle='--', label="SLA Target (100ms)")
    
    plt.xlabel("Frame ID")
    plt.ylabel("Latency (ms)")
    plt.title(f"Pipeline Latency - {prefix}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(current_plot_dir / "latency_curve.png")
    plt.close()

    # 2. Latency Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(df["e2e_latency_ms"], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=df["e2e_latency_ms"].median(), color='red', linestyle='-', label=f"Median: {df['e2e_latency_ms'].median():.1f}ms")
    plt.axvline(x=df["e2e_latency_ms"].quantile(0.95), color='darkred', linestyle='--', label=f"p95: {df['e2e_latency_ms'].quantile(0.95):.1f}ms")
    
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.title(f"E2E Latency Distribution - {prefix}")
    plt.legend()
    plt.savefig(current_plot_dir / "latency_distribution.png")
    plt.close()

    # 3. System Metrics (CPU/MEM)
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    ax1.set_xlabel("Frame ID")
    ax1.set_ylabel("CPU Usage (%)", color='tab:blue')
    ax1.plot(df["cpu_percent"], color='tab:blue', alpha=0.5, label="CPU %")
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel("Memory Usage (MB)", color='tab:green')
    ax2.plot(df["memory_mb"], color='tab:green', label="Memory MB")
    ax2.tick_params(axis='y', labelcolor='tab:green')
    
    plt.title(f"System Resource Usage - {prefix}")
    fig.tight_layout()
    plt.savefig(current_plot_dir / "system_resources.png")
    plt.close()

    # 4. SLA Violations Timeline
    plt.figure(figsize=(12, 2))
    plt.fill_between(range(len(df)), df["sla_violation"].astype(int), color='red', alpha=0.3)
    plt.plot(df["sla_violation"].astype(int), color='red', linewidth=0.5)
    plt.yticks([0, 1], ["OK", "Violation"])
    plt.title(f"SLA Violation Events - {prefix}")
    plt.savefig(current_plot_dir / "sla_violations.png")
    plt.close()

if __name__ == "__main__":
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process all metrics CSVs in the benchmark directory
    csv_files = list(BENCHMARK_DIR.glob("metrics_*.csv"))
    if not csv_files:
        logger.error(f"No benchmark CSV files found in {BENCHMARK_DIR}")
    else:
        for csv_file in csv_files:
            prefix = csv_file.stem.replace("metrics_", "")
            generate_plots(csv_file, prefix)
        logger.info(f"✅ All plots generated in {PLOT_DIR}")
