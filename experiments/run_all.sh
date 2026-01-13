#!/bin/bash
# run_all.sh: Run the full pipeline for experiments

set -e

echo "Starting VeriRAG Experiments..."

# 1. Build the corpus (using default config)
echo "Building Corpus..."
python src/cli.py build --config configs/default.yaml

# 2. Run Evaluation
echo "Running Evaluation..."
python src/cli.py eval --config configs/default.yaml

echo "All experiments completed."
