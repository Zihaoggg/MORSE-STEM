from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import ReplaySample, write_replay_sample


def parse_mode_spec(spec: str) -> tuple[str, str, float]:
    try:
        mode, key, cost = spec.split(":")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"mode spec must look like mode:key:cost, got {spec!r}"
        ) from exc
    return mode, key, float(cost)


def coerce_grid(values: np.ndarray, key: str) -> list[list[float]]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{key} must be 2D, got shape {array.shape}")
    return array.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a collection of raw .npz grids into replay samples.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scout-key", required=True)
    parser.add_argument("--science-key", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-format", choices=["json", "npz"], default="npz")
    parser.add_argument("--mode", action="append", required=True, help="mode:key:cost")
    parser.add_argument("--material-family")
    parser.add_argument("--session-prefix")
    args = parser.parse_args()

    mode_specs = [parse_mode_spec(spec) for spec in args.mode]
    files = sorted(args.input_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, file in enumerate(files):
        with np.load(file, allow_pickle=False) as raw:
            scout_map = coerce_grid(raw[args.scout_key], args.scout_key)
            science_map = coerce_grid(raw[args.science_key], args.science_key)
            mode_maps = {}
            costs = {"scout": 1.0}
            for mode, key, cost in mode_specs:
                mode_maps[mode] = coerce_grid(raw[key], key)
                costs[mode] = cost

        sample_id = file.stem
        metadata = {
            "source_file": file.name,
        }
        if args.material_family:
            metadata["material_family"] = args.material_family
        if args.session_prefix:
            metadata["session"] = f"{args.session_prefix}-{idx:03d}"

        sample = ReplaySample(
            sample_id=sample_id,
            split=args.split,
            scout_map=scout_map,
            mode_maps=mode_maps,
            costs=costs,
            science_map=science_map,
            metadata=metadata,
        )
        write_replay_sample(args.output_dir / f"{sample_id}.{args.output_format}", sample)

    print(f"Converted {len(files)} files into replay format at {args.output_dir}")


if __name__ == "__main__":
    main()
