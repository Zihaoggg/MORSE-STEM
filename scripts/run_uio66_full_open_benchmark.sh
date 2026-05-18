#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PAIRED_DIR="${PAIRED_DIR:-data/uio66_real_all}"
PAIRED_64_DIR="${PAIRED_64_DIR:-data/uio66_real_all_64}"
SCOUT_DIR="${SCOUT_DIR:-data/uio66_haadf_npz}"
SPARSE_INPUT="${SPARSE_INPUT:-data/external/uio66_4dstem.zip}"
BUDGET="${BUDGET:-120}"
WIDTH="${WIDTH:-64}"

mkdir -p results

python scripts/build_uio66_multimodal_replay.py \
  --sparse-input "$SPARSE_INPUT" \
  --scout-dir "$SCOUT_DIR" \
  --output-dir "$PAIRED_DIR" \
  --skip-missing-scout \
  --progress-every 0

python scripts/validate_replay_dataset.py --dataset "$PAIRED_DIR"

python scripts/downsample_replay_dataset.py \
  --input "$PAIRED_DIR" \
  --output-dir "$PAIRED_64_DIR" \
  --width "$WIDTH"

python scripts/validate_replay_dataset.py --dataset "$PAIRED_64_DIR"

python scripts/run_replay_benchmark.py \
  --dataset "$PAIRED_64_DIR" \
  --split test \
  --budget "$BUDGET" \
  --reward-source science \
  --controllers myopic_scalar safe_conformal budgeted_hierarchical \
  --output results/uio66_real_all_64_science_benchmark.json

python scripts/run_replay_benchmark.py \
  --dataset "$PAIRED_64_DIR" \
  --split test \
  --budget "$BUDGET" \
  --reward-source multimodal_discovery \
  --target-quantile 0.95 \
  --controllers myopic_scalar safe_conformal budgeted_hierarchical \
  --output results/uio66_real_all_64_multimodal_discovery_benchmark.json
