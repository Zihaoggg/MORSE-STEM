# MORSE-STEM

Code and processed data for an automated STEM replay benchmark.

## Repository Structure

```text
src/stem_autoexp/     Core replay environment, controllers, and benchmark utilities
scripts/              Data conversion, validation, and benchmark scripts
data/                 Processed replay datasets used by the experiments
results/              Machine-readable benchmark outputs
requirements.txt      Python dependencies
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick Checks

Validate the processed 69-scan UiO-66 replay dataset:

```bash
python scripts/validate_replay_dataset.py --dataset data/uio66_real_all_64
```

Run the scalar science-reward benchmark:

```bash
python scripts/run_replay_benchmark.py \
  --dataset data/uio66_real_all_64 \
  --split test \
  --budget 120 \
  --reward-source science \
  --controllers myopic_scalar safe_conformal budgeted_hierarchical \
  --output results/reproduced_uio66_real_all_64_science_benchmark.json
```

Run the multimodal-discovery benchmark:

```bash
python scripts/run_replay_benchmark.py \
  --dataset data/uio66_real_all_64 \
  --split test \
  --budget 120 \
  --reward-source multimodal_discovery \
  --target-quantile 0.95 \
  --controllers myopic_scalar safe_conformal budgeted_hierarchical \
  --output results/reproduced_uio66_real_all_64_multimodal_discovery_benchmark.json
```

Run the four-controller benchmark including the scout-aware greedy comparator:

```bash
python scripts/run_full69_greedy_baseline.py \
  --dataset data/uio66_real_all_64 \
  --existing-science results/uio66_real_all_64_science_benchmark.json \
  --existing-multimodal results/uio66_real_all_64_multimodal_discovery_benchmark.json \
  --output results/reproduced_uio66_real_all_64_greedy_baseline.json
```

## Data

The repository includes processed `.npz` replay files and benchmark `.json` outputs. Raw multi-GB microscopy archives are not included.

The UiO-66 raw data used to build the processed replay benchmark are publicly available from Zenodo:

```text
Saha and Ercius, Parallel-beam 4D-STEM tilt series on the metal-organic framework UiO-66
DOI: 10.5281/zenodo.13697939
```

The processed full benchmark in `data/uio66_real_all_64/` contains 69 paired replay samples on a `64 x 64` grid.
