from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import load_replay_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a dense replay dataset for automated STEM.")
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    samples = load_replay_samples(args.dataset, split="all")
    if not samples:
        raise SystemExit(f"No replay samples found in {args.dataset}")

    split_counter = Counter(sample.split for sample in samples)
    width_set = sorted({sample.width for sample in samples})
    height_set = sorted({sample.height for sample in samples})
    mode_counter = Counter()
    material_counter = Counter()

    for sample in samples:
        mode_counter.update(sample.mode_maps.keys())
        material = sample.metadata.get("material_family")
        if material is not None:
            material_counter.update([str(material)])

    print(f"Samples: {len(samples)}")
    print(f"Splits: {dict(split_counter)}")
    print(f"Widths: {width_set}")
    print(f"Heights: {height_set}")
    print(f"Modes seen: {dict(mode_counter)}")
    if material_counter:
        print(f"Material families: {dict(material_counter)}")

    first = samples[0]
    print(f"Example sample: {first.sample_id} split={first.split}")
    print(f"Costs: {first.costs}")


if __name__ == "__main__":
    main()
