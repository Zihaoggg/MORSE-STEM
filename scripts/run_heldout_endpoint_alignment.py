from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from attach_external_scout_to_replay import resize_grid
from convert_stempy_sparse_hdf5_to_replay import (
    accumulate_sparse_maps,
    load_scan_positions,
    radial_labels,
    require_attr_pair,
)
from stem_autoexp.replay import ReplaySample, load_replay_samples


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def load_unique_samples(dataset_paths: list[Path], split: str) -> list[ReplaySample]:
    unique: dict[str, ReplaySample] = {}
    for dataset in dataset_paths:
        for sample in load_replay_samples(dataset, split=split):
            unique.setdefault(sample.sample_id, sample)
    return [unique[sample_id] for sample_id in sorted(unique)]


def multimodal_reward_map(sample: ReplaySample) -> np.ndarray:
    science = np.asarray(sample.science_map, dtype=np.float64)
    scout = np.asarray(sample.scout_map, dtype=np.float64)
    hrstem = np.asarray(sample.mode_maps["hrstem"], dtype=np.float64)
    spectrum = np.asarray(sample.mode_maps["spectrum"], dtype=np.float64)
    contrast_ratio = np.abs(spectrum - hrstem) / (0.05 + spectrum + hrstem)
    dark_spectrum = (1.0 - scout) * spectrum
    return science + contrast_ratio + 2.0 * dark_spectrum


def downsample_and_normalize(values: np.ndarray, width: int, height: int) -> np.ndarray:
    return normalize_map(resize_grid(np.asarray(values, dtype=np.float64), (width, height)))


def exact_two_sided_sign_test(wins: int, losses: int) -> float:
    total = wins + losses
    if total == 0:
        return 1.0
    smaller_tail = min(wins, losses)
    tail_mass = sum(math.comb(total, idx) for idx in range(smaller_tail + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail_mass)


def wilson_interval95(successes: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 1.0]
    z_score = 1.959963984540054
    fraction = successes / total
    denominator = 1.0 + (z_score**2) / total
    centre = (fraction + (z_score**2) / (2.0 * total)) / denominator
    margin = (
        z_score
        * math.sqrt((fraction * (1.0 - fraction) + (z_score**2) / (4.0 * total)) / total)
        / denominator
    )
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def bootstrap_mean_ci95(values: list[float], seed: int = 0, draws: int = 20_000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = array[rng.integers(0, len(array), size=(draws, len(array)))]
    means = samples.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def top_fraction_stats(predicted_map: np.ndarray, endpoint_map: np.ndarray, top_fraction: float) -> dict[str, float]:
    flat_pred = predicted_map.reshape(-1)
    flat_endpoint = endpoint_map.reshape(-1)
    top_count = max(1, int(round(top_fraction * flat_endpoint.size)))
    endpoint_top = set(np.argpartition(flat_endpoint, -top_count)[-top_count:])
    predicted_top = set(np.argpartition(flat_pred, -top_count)[-top_count:])
    return {
        "mean_endpoint_in_predicted_top": float(flat_endpoint[list(predicted_top)].mean()),
        "endpoint_top_recall": float(len(endpoint_top & predicted_top) / len(endpoint_top)),
        "top_count": int(top_count),
    }


def build_endpoint_maps(sample: ReplaySample, event_maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    width = sample.width
    height = sample.height
    scout = np.asarray(sample.scout_map, dtype=np.float64)
    total = event_maps["total"]
    adf = event_maps["adf"]
    haadf = event_maps["haadf"]
    denom = np.clip(total, 1e-12, None)

    total_map = downsample_and_normalize(total, width, height)
    haadf_fraction = downsample_and_normalize(haadf / denom, width, height)
    raw_balance = downsample_and_normalize(np.abs(haadf - adf) / denom, width, height)
    dark_haadf_fraction = normalize_map(haadf_fraction * (1.0 - scout))
    dark_balance = normalize_map(raw_balance * (1.0 - scout))

    return {
        "total": total_map,
        "haadf_fraction": haadf_fraction,
        "raw_balance": raw_balance,
        "dark_haadf_fraction": dark_haadf_fraction,
        "dark_balance": dark_balance,
    }


def accumulate_event_maps(hdf5_path: Path, progress_every: int) -> dict[str, np.ndarray]:
    import h5py

    with h5py.File(hdf5_path, "r") as handle:
        electron_events = handle["electron_events"]
        frames_dataset = electron_events["frames"]
        scan_positions_dataset = electron_events["scan_positions"]
        detector_shape = require_attr_pair(frames_dataset.attrs, prefix="N")
        scan_shape = require_attr_pair(scan_positions_dataset.attrs, prefix="N")
        coords = load_scan_positions(
            scan_positions_dataset,
            n_frames=len(frames_dataset),
            scan_shape=scan_shape,
            coordinate_order="auto",
        )
        detector_labels = radial_labels(
            shape=detector_shape,
            bf_radius=12.0,
            adf_inner=20.0,
            adf_outer=60.0,
            haadf_inner=80.0,
        )
        event_maps, _ = accumulate_sparse_maps(
            frames_dataset=frames_dataset,
            coords=coords,
            scan_shape=scan_shape,
            detector_labels=detector_labels,
            progress_every=progress_every,
        )
    return event_maps


def build_markdown_report(payload: dict) -> str:
    lines = [
        "# Held-out Endpoint Alignment",
        "",
        f"- datasets: `{', '.join(payload['config']['datasets'])}`",
        f"- zip archive: `{payload['config']['zip_path']}`",
        f"- split: `{payload['config']['split']}`",
        f"- top fraction: `{100.0 * payload['config']['top_fraction']:.1f}%`",
        f"- unique samples: `{payload['num_samples']}`",
        f"- sample ids: `{', '.join(payload['sample_ids'])}`",
        "",
        "## Main takeaways",
        "",
    ]

    for endpoint_name in payload["endpoint_order"]:
        endpoint = payload["aggregates"][endpoint_name]
        mean_stats = endpoint["mean_endpoint_in_predicted_top"]
        recall_stats = endpoint["endpoint_top_recall"]
        lines.extend(
            [
                (
                    f"- `{endpoint_name}`: `multimodal` wins `{mean_stats['multimodal_wins']}/"
                    f"{mean_stats['multimodal_wins'] + mean_stats['science_wins']}` scans on mean held-out value in predicted top regions, "
                    f"with mean delta `{mean_stats['mean_delta_mm_minus_science']:.4f}` and sign-test `p={mean_stats['sign_test_pvalue_two_sided']:.3g}`."
                ),
                (
                    f"  recall comparison: `multimodal` wins `{recall_stats['multimodal_wins']}/"
                    f"{recall_stats['multimodal_wins'] + recall_stats['science_wins']}` scans, mean delta `{recall_stats['mean_delta_mm_minus_science']:.4f}`."
                ),
            ]
        )

    lines.extend(["", "## Endpoint summaries", ""])
    for endpoint_name in payload["endpoint_order"]:
        endpoint = payload["aggregates"][endpoint_name]
        mean_stats = endpoint["mean_endpoint_in_predicted_top"]
        recall_stats = endpoint["endpoint_top_recall"]
        lines.extend(
            [
                f"### {endpoint_name}",
                "",
                f"- interpretation: {endpoint['description']}",
                (
                    f"- mean held-out value in predicted top regions: science `{mean_stats['science_mean']:.4f}`, "
                    f"multimodal `{mean_stats['multimodal_mean']:.4f}`"
                ),
                (
                    f"- multimodal minus science delta: `{mean_stats['mean_delta_mm_minus_science']:.4f}` "
                    f"(95% bootstrap CI `{mean_stats['bootstrap_ci95_mean_delta'][0]:.4f}` to "
                    f"`{mean_stats['bootstrap_ci95_mean_delta'][1]:.4f}`)"
                ),
                (
                    f"- scan wins: science `{mean_stats['science_wins']}`, multimodal `{mean_stats['multimodal_wins']}`, ties `{mean_stats['ties']}`; "
                    f"multimodal win rate `{100.0 * mean_stats['multimodal_win_rate']:.1f}%` "
                    f"(95% CI `{100.0 * mean_stats['multimodal_win_rate_ci95'][0]:.1f}%` to "
                    f"`{100.0 * mean_stats['multimodal_win_rate_ci95'][1]:.1f}%`)"
                ),
                f"- exact two-sided sign test: `p={mean_stats['sign_test_pvalue_two_sided']:.3g}`",
                (
                    f"- endpoint-top recall: science `{recall_stats['science_mean']:.4f}`, multimodal `{recall_stats['multimodal_mean']:.4f}`, "
                    f"delta `{recall_stats['mean_delta_mm_minus_science']:.4f}`"
                ),
                "",
            ]
        )
    return "\n".join(lines)


def summarize_pairwise(science_values: list[float], multimodal_values: list[float], seed: int) -> dict[str, float | list[float]]:
    deltas = [mm - sci for sci, mm in zip(science_values, multimodal_values)]
    mm_wins = sum(delta > 1e-9 for delta in deltas)
    sci_wins = sum(delta < -1e-9 for delta in deltas)
    ties = len(deltas) - mm_wins - sci_wins
    effective_total = mm_wins + sci_wins
    return {
        "science_mean": statistics.fmean(science_values),
        "multimodal_mean": statistics.fmean(multimodal_values),
        "mean_delta_mm_minus_science": statistics.fmean(deltas),
        "median_delta_mm_minus_science": statistics.median(deltas),
        "bootstrap_ci95_mean_delta": bootstrap_mean_ci95(deltas, seed=seed),
        "science_wins": sci_wins,
        "multimodal_wins": mm_wins,
        "ties": ties,
        "multimodal_win_rate": 0.0 if effective_total == 0 else mm_wins / effective_total,
        "multimodal_win_rate_ci95": wilson_interval95(mm_wins, effective_total),
        "sign_test_pvalue_two_sided": exact_two_sided_sign_test(mm_wins, sci_wins),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare science and multimodal reward maps against held-out detector-derived endpoints.")
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-fraction", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "uio66_subset13_heldout_alignment.json")
    parser.add_argument("--report-md", type=Path)
    parser.add_argument("--progress-every", type=int, default=0)
    args = parser.parse_args()

    samples = load_unique_samples(args.datasets, split=args.split)
    if not samples:
        raise SystemExit("No replay samples found for the requested datasets and split.")

    endpoint_specs = {
        "total": "held-out raw total-count intensity proxy",
        "haadf_fraction": "held-out high-angle fraction proxy",
        "raw_balance": "held-out raw ADF-vs-HAADF imbalance proxy",
        "dark_haadf_fraction": "held-out dark high-angle fraction proxy",
        "dark_balance": "held-out dark raw-balance proxy",
    }

    payload = {
        "config": {
            "zip_path": str(args.zip_path),
            "datasets": [str(path) for path in args.datasets],
            "split": args.split,
            "top_fraction": args.top_fraction,
        },
        "num_samples": len(samples),
        "sample_ids": [sample.sample_id for sample in samples],
        "endpoint_order": list(endpoint_specs.keys()),
        "per_scan": [],
        "aggregates": {},
    }

    zip_file = zipfile.ZipFile(args.zip_path)
    try:
        for sample in samples:
            source_file = str(sample.metadata.get("source_file", ""))
            if not source_file:
                raise SystemExit(f"Missing source_file metadata for {sample.sample_id}")
            print(f"Processing {sample.sample_id} from {source_file}", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"heldout_{sample.sample_id}_") as tmpdir:
                extracted_path = Path(tmpdir) / Path(source_file).name
                with zip_file.open(source_file) as src, extracted_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                event_maps = accumulate_event_maps(extracted_path, progress_every=args.progress_every)

            science_map = np.asarray(sample.science_map, dtype=np.float64)
            multimodal_map = multimodal_reward_map(sample)
            endpoint_maps = build_endpoint_maps(sample, event_maps)

            scan_row = {"sample_id": sample.sample_id, "source_file": source_file, "endpoints": {}}
            for endpoint_name, endpoint_map in endpoint_maps.items():
                science_stats = top_fraction_stats(science_map, endpoint_map, args.top_fraction)
                multimodal_stats = top_fraction_stats(multimodal_map, endpoint_map, args.top_fraction)
                scan_row["endpoints"][endpoint_name] = {
                    "science": science_stats,
                    "multimodal": multimodal_stats,
                }
            payload["per_scan"].append(scan_row)

        for endpoint_name, description in endpoint_specs.items():
            science_mean_values = []
            multimodal_mean_values = []
            science_recall_values = []
            multimodal_recall_values = []
            for scan_row in payload["per_scan"]:
                endpoint_row = scan_row["endpoints"][endpoint_name]
                science_mean_values.append(endpoint_row["science"]["mean_endpoint_in_predicted_top"])
                multimodal_mean_values.append(endpoint_row["multimodal"]["mean_endpoint_in_predicted_top"])
                science_recall_values.append(endpoint_row["science"]["endpoint_top_recall"])
                multimodal_recall_values.append(endpoint_row["multimodal"]["endpoint_top_recall"])
            payload["aggregates"][endpoint_name] = {
                "description": description,
                "mean_endpoint_in_predicted_top": summarize_pairwise(
                    science_mean_values,
                    multimodal_mean_values,
                    seed=1000 + len(payload["aggregates"]),
                ),
                "endpoint_top_recall": summarize_pairwise(
                    science_recall_values,
                    multimodal_recall_values,
                    seed=2000 + len(payload["aggregates"]),
                ),
            }
    finally:
        zip_file.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)

    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(build_markdown_report(payload), encoding="utf-8")
        print(f"Wrote {args.report_md}", flush=True)


if __name__ == "__main__":
    main()
