#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 默认复现呈交实验；批量训练与图形评估分别使用合适的入口。
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' 'Usage: bash scripts/eval_all.sh [seed=42]' 'Optional: LIERECT_PYTHON=.venv/bin/python'
    exit 0
fi
lierect_seed="${1:-42}"
lierect_python="${LIERECT_PYTHON:-.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1
mkdir -p results

env MUJOCO_GL=egl "$lierect_python" -B -m scripts.benchmark_latency --seed "$lierect_seed"
env -u MUJOCO_GL "$lierect_python" -B -m sim.arm_benchmark --ur5e --reflow-only \
    --seed "$lierect_seed" --output results/ur5e_seed42.json --observations results/ur5e_seed42_observations.npz
"$lierect_python" -B -m scripts.analyze_failures
"$lierect_python" -B -m scripts.ablation_no_retrain
"$lierect_python" -B -m scripts.baselines_comparison train --seed "$lierect_seed"
env -u MUJOCO_GL "$lierect_python" -B -m scripts.baselines_comparison evaluate --seed "$lierect_seed"
env MUJOCO_GL=egl "$lierect_python" -B -m scripts.visualize_deliverables
