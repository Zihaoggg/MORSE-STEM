from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import ReplaySample, load_replay_samples, write_replay_sample


SCAN_ID_PATTERN = re.compile(r"(scan\d+)", re.IGNORECASE)
UIO66_ID_PATTERN = re.compile(r"(?<!\d)(\d{5})(?!\d)")


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def extract_scan_key(value: str) -> str | None:
    match = SCAN_ID_PATTERN.search(value)
    if match is not None:
        return match.group(1).lower()

    matches = UIO66_ID_PATTERN.findall(value)
    if not matches:
        return None
    return f"scan{int(matches[-1])}"


def resize_grid(values: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_shape
    source_h, source_w = values.shape
    if (source_h, source_w) == (target_h, target_w):
        return values.astype(np.float64, copy=False)

    x_old = np.arange(source_w, dtype=np.float64)
    x_new = np.linspace(0.0, max(source_w - 1, 0), target_w)
    interp_x = np.vstack([np.interp(x_new, x_old, row) for row in values])

    y_old = np.arange(source_h, dtype=np.float64)
    y_new = np.linspace(0.0, max(source_h - 1, 0), target_h)
    interp_y = np.vstack(
        [np.interp(y_new, y_old, interp_x[:, col]) for col in range(interp_x.shape[1])]
    ).T
    return interp_y.astype(np.float64, copy=False)


def load_external_scout(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        if "image" not in data:
            raise SystemExit(f"External scout file {path} does not contain an 'image' array.")
        image = np.asarray(data["image"], dtype=np.float64)
        metadata_json = data.get("metadata_json")
        metadata = json.loads(str(metadata_json.item())) if metadata_json is not None else {}
    if image.ndim != 2:
        raise SystemExit(f"External scout file {path} must contain a 2D image.")
    return image, metadata


def build_scout_index(scout_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for file in sorted(scout_dir.iterdir()):
        if file.suffix.lower() != ".npz":
            continue
        candidates = {file.stem.lower()}
        scan_key = extract_scan_key(file.stem)
        if scan_key is not None:
            candidates.add(scan_key)
        for key in candidates:
            index[key] = file
    if not index:
        raise SystemExit(f"No external scout NPZ files found in {scout_dir}")
    return index


def choose_scout_path(sample: ReplaySample, scout_index: dict[str, Path]) -> Path | None:
    sample_candidates = [sample.sample_id.lower()]
    sample_scan = extract_scan_key(sample.sample_id)
    if sample_scan is not None:
        sample_candidates.append(sample_scan)

    metadata_candidates = [
        str(sample.metadata.get("source_file", "")),
        str(sample.metadata.get("paired_scan_id", "")),
        str(sample.metadata.get("sample_alias", "")),
    ]
    for value in metadata_candidates:
        if value:
            sample_candidates.append(value.lower())
            scan_key = extract_scan_key(value)
            if scan_key is not None:
                sample_candidates.append(scan_key)

    for candidate in sample_candidates:
        if candidate in scout_index:
            return scout_index[candidate]
    return None


def attach_scout(sample: ReplaySample, scout_path: Path, scout_cost: float | None) -> ReplaySample:
    image, scout_metadata = load_external_scout(scout_path)
    target_shape = (sample.width, sample.height)
    resized = resize_grid(image, target_shape=target_shape)
    normalized = normalize_map(resized)

    updated_costs = dict(sample.costs)
    if scout_cost is not None:
        updated_costs["scout"] = float(scout_cost)

    updated_metadata = dict(sample.metadata)
    updated_metadata["external_scout"] = {
        "source_file": scout_path.name,
        "source_path": str(scout_path),
        "original_shape": list(image.shape),
        "target_shape": list(target_shape),
        "metadata": scout_metadata,
    }
    updated_metadata["sample_alias"] = scout_path.stem
    updated_metadata["paired_scan_id"] = extract_scan_key(scout_path.stem) or scout_path.stem

    return ReplaySample(
        sample_id=sample.sample_id,
        split=sample.split,
        scout_map=normalized.tolist(),
        mode_maps=sample.mode_maps,
        costs=updated_costs,
        science_map=sample.science_map,
        metadata=updated_metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attach external scout NPZ images to replay samples by sample id or scan id."
    )
    parser.add_argument("--replay-input", type=Path, required=True)
    parser.add_argument("--scout-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="all")
    parser.add_argument("--scout-cost", type=float, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    scout_index = build_scout_index(args.scout_dir)
    samples = load_replay_samples(args.replay_input, split=args.split)
    if not samples:
        raise SystemExit(f"No replay samples found in {args.replay_input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    attached = 0
    skipped: list[str] = []
    manifest: list[dict[str, Any]] = []

    for sample in samples:
        scout_path = choose_scout_path(sample, scout_index)
        if scout_path is None:
            skipped.append(sample.sample_id)
            if args.strict:
                raise SystemExit(f"No external scout match found for sample {sample.sample_id}")
            continue

        updated = attach_scout(sample, scout_path=scout_path, scout_cost=args.scout_cost)
        output_path = args.output_dir / f"{sample.sample_id}.npz"
        write_replay_sample(output_path, updated)
        attached += 1
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "output_file": output_path.name,
                "scout_file": scout_path.name,
                "split": sample.split,
                "size": [updated.width, updated.height],
            }
        )
        print(f"Attached {scout_path.name} -> {output_path.name}")

    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "attached": attached,
                "skipped": skipped,
                "files": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote manifest to {manifest_path}")
    if skipped:
        print(f"Skipped {len(skipped)} sample(s): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
