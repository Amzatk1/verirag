import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

def create_plots(csv_path: str, output_dir: str):
    """
    Generates evaluation plots from the CSV report.
    - Latency distribution (Histogram)
    - SRC/UCR Comparison (Bar Chart)
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[Plots] Could not read CSV {csv_path}: {e}")
        return

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Ensure required columns exist
    # We will try to plot what we can, instead of hard failing.
    cols = df.columns


    # 1. Latency Distribution
    try:
        plt.figure(figsize=(10, 6))
        plt.hist(df['latency'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        plt.title("Latency Distribution")
        plt.xlabel("Latency (seconds)")
        plt.ylabel("Frequency")
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.savefig(out_path / "latency_distribution.png")
        plt.close()
    except Exception as e:
        print(f"[Plots] Failed to plot latency: {e}")

    # 2. SRC vs UCR Average
    if 'src' in df.columns and 'ucr' in df.columns:
        try:
            plt.figure(figsize=(8, 6))
            means = df[['src', 'ucr']].mean()
            colors = ['#2ecc71', '#e74c3c'] # Green for SRC, Red for UCR
            means.plot(kind='bar', color=colors, edgecolor='black', rot=0)
            plt.title("Average SRC vs UCR")
            plt.ylabel("Rate (0.0 - 1.0)")
            plt.ylim(0, 1.0)
            for i, v in enumerate(means):
                plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
            
            plt.savefig(out_path / "src_ucr_bar.png")
            plt.close()
        except Exception as e:
            print(f"[Plots] Failed to plot SRC/UCR: {e}")

    print(f"[Plots] Saved figures to {out_path}")
