from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stem_autoexp.replay import ReplaySample, load_replay_samples, write_replay_sample

from attach_external_scout_to_replay import resize_grid


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def downsample_sample(sample: ReplaySample, target_width: int, target_height: int) -> ReplaySample:
    scout = normalize_map(
        resize_grid(np.asarray(sample.scout_map, dtype=np.float64), (target_width, target_height))
    )
    science = normalize_map(
        resize_grid(np.asarray(sample.science_map, dtype=np.float64), (target_width, target_height))
    )
    mode_maps = {
        mode: normalize_map(
            resize_grid(np.asarray(values, dtype=np.float64), (target_width, target_height))
        ).tolist()
        for mode, values in sample.mode_maps.items()
    }

    metadata = dict(sample.metadata)
    metadata["downsampled_from"] = {
        "width": sample.width,
        "height": sample.height,
    }
    metadata["downsampled_to"] = {
        "width": target_width,
        "height": target_height,
    }

    return ReplaySample(
        sample_id=sample.sample_id,
        split=sample.split,
        scout_map=scout.tolist(),
        mode_maps=mode_maps,
        costs=dict(sample.costs),
        science_map=science.tolist(),
        metadata=metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Downsample replay samples while preserving aligned scout/mode/science grids."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="all")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, default=None)
    args = parser.parse_args()

    target_height = args.height if args.height is not None else args.width
    samples = load_replay_samples(args.input, split=args.split)
    if not samples:
        raise SystemExit(f"No replay samples found in {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for sample in samples:
        downsampled = downsample_sample(
            sample,
            target_width=args.width,
            target_height=target_height,
        )
        output_path = args.output_dir / f"{sample.sample_id}.npz"
        write_replay_sample(output_path, downsampled)
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "output_file": output_path.name,
                "original_size": [sample.width, sample.height],
                "downsampled_size": [downsampled.width, downsampled.height],
                "split": sample.split,
            }
        )
        print(f"Wrote {output_path}")

    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "num_samples": len(manifest),
                "files": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
