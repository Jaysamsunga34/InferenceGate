#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

echo "=========================================================="
echo " Executing InferenceGate Benchmark Suite (Experiments 1–9)"
echo "=========================================================="

python3 benchmarks/run_experiments.py

echo "Results written to:   $DIR/experiments/results"
echo "Figures written to:   $DIR/experiments/figures"
echo "Done!"
