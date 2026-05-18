from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import build_synthetic_replay_sample, write_replay_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a demo dense replay dataset for automated STEM.")
    parser.add_argument("--train-samples", type=int, default=6)
    parser.add_argument("--test-samples", type=int, default=4)
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--format", choices=["json", "npz"], default="json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "demo_replay")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx in range(args.train_samples):
        sample = build_synthetic_replay_sample(
            sample_id=f"train_{idx:03d}",
            split="train",
            size=args.size,
            seed=args.seed_offset + idx,
        )
        path = args.output_dir / f"{sample.sample_id}.{args.format}"
        write_replay_sample(path, sample)
        records.append({"sample_id": sample.sample_id, "split": sample.split, "path": path.name})

    for idx in range(args.test_samples):
        sample = build_synthetic_replay_sample(
            sample_id=f"test_{idx:03d}",
            split="test",
            size=args.size,
            seed=args.seed_offset + 10_000 + idx,
        )
        path = args.output_dir / f"{sample.sample_id}.{args.format}"
        write_replay_sample(path, sample)
        records.append({"sample_id": sample.sample_id, "split": sample.split, "path": path.name})

    manifest = {
        "dataset_name": "demo_replay",
        "generator": "scripts/make_demo_replay_dataset.py",
        "config": {
            "train_samples": args.train_samples,
            "test_samples": args.test_samples,
            "size": args.size,
            "seed_offset": args.seed_offset,
        },
        "records": records,
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(records)} replay records to {args.output_dir}")


if __name__ == "__main__":
    main()
