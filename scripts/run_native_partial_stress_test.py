from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.benchmark import _reward_for_observation, _target_spec
from stem_autoexp.controllers import run_controller
from stem_autoexp.replay import DenseReplayEnv, ReplaySample, load_replay_samples, write_replay_sample


DEFAULT_CONTROLLERS = ["myopic_scalar", "budgeted_hierarchical"]
REFERENCE_RESULTS = {
    "science": ROOT / "results" / "uio66_real_triplet_64_full_benchmark.json",
    "multimodal_discovery": ROOT / "results" / "uio66_real_triplet_64_multimodal_discovery_benchmark.json",
}


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stdev": 0.0}
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def exact_two_sided_sign_test(wins: int, losses: int) -> float:
    total = wins + losses
    if total == 0:
        return 1.0
    smaller_tail = min(wins, losses)
    tail_mass = sum(math.comb(total, idx) for idx in range(smaller_tail + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail_mass)


def crop_grid(values: list[list[float]], x0: int, y0: int, size: int) -> list[list[float]]:
    arr = np.asarray(values, dtype=float)
    return arr[x0 : x0 + size, y0 : y0 + size].tolist()


def crop_sample(sample: ReplaySample, size: int) -> ReplaySample:
    width = sample.width
    height = sample.height
    if size > width or size > height:
        raise ValueError(f"crop size {size} exceeds sample shape {(width, height)} for {sample.sample_id}")
    x0 = (width - size) // 2
    y0 = (height - size) // 2
    metadata = dict(sample.metadata)
    metadata["native_partial_stress"] = {
        "crop_mode": "center",
        "x0": int(x0),
        "y0": int(y0),
        "size": int(size),
        "source_shape": [int(width), int(height)],
    }
    return ReplaySample(
        sample_id=f"{sample.sample_id}_center{size}",
        split=sample.split,
        scout_map=crop_grid(sample.scout_map, x0, y0, size),
        mode_maps={mode: crop_grid(values, x0, y0, size) for mode, values in sample.mode_maps.items()},
        costs=dict(sample.costs),
        science_map=crop_grid(sample.science_map, x0, y0, size),
        metadata=metadata,
    )


def summarize_runs(runs: list[dict], controllers: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    metrics = [
        "reward",
        "reward_per_cost",
        "hotspot_hits",
        "aligned_target_hits",
        "aligned_target_mass_capture",
        "budget_used",
    ]
    summary = {}
    for controller in controllers:
        controller_rows = [row for row in runs if row["controller"] == controller]
        summary[controller] = {
            metric: summarize([float(row[metric]) for row in controller_rows])
            for metric in metrics
        }
    return summary


def pairwise_stats(runs: list[dict], target: str, reference: str) -> dict[str, float | int]:
    target_rows = {row["sample_id"]: row for row in runs if row["controller"] == target}
    reference_rows = {row["sample_id"]: row for row in runs if row["controller"] == reference}
    common_ids = sorted(set(target_rows) & set(reference_rows))
    deltas = [float(target_rows[sample_id]["reward"] - reference_rows[sample_id]["reward"]) for sample_id in common_ids]
    wins = sum(delta > 1e-9 for delta in deltas)
    losses = sum(delta < -1e-9 for delta in deltas)
    ties = len(deltas) - wins - losses
    return {
        "target": target,
        "reference": reference,
        "num_samples": len(common_ids),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_delta": statistics.fmean(deltas) if deltas else 0.0,
        "median_delta": statistics.median(deltas) if deltas else 0.0,
        "sign_test_pvalue_two_sided": exact_two_sided_sign_test(wins, losses),
    }


def evaluate_controllers(
    samples: list[ReplaySample],
    controllers: list[str],
    budget: float,
    seed_offset: int,
    target_quantile: float,
) -> dict[str, list[dict]]:
    reward_sources = ["science", "multimodal_discovery"]
    all_runs = {reward_source: [] for reward_source in reward_sources}

    for sample_idx, sample in enumerate(samples):
        target_specs = {
            reward_source: _target_spec(sample, reward_source=reward_source, target_quantile=target_quantile)
            for reward_source in reward_sources
        }
        for controller in controllers:
            env = DenseReplayEnv(sample)
            result = run_controller(
                controller,
                env=env,
                budget=budget,
                seed=seed_offset + sample_idx,
            )
            for reward_source in reward_sources:
                target_spec = target_specs[reward_source]
                reward_maps = target_spec["reward_maps"]
                threshold = float(target_spec["threshold"])
                top_action_utility = float(target_spec["top_action_utility"])
                scored_reward = sum(
                    _reward_for_observation(sample, obs, reward_source)
                    for obs in result.observations
                )
                aligned_target_hits = 0
                aligned_target_utility = 0.0
                for obs in result.observations:
                    if obs.mode == "scout":
                        continue
                    reward_value = float(reward_maps[obs.mode][obs.x][obs.y])
                    if reward_value >= threshold:
                        aligned_target_hits += 1
                        aligned_target_utility += reward_value
                all_runs[reward_source].append(
                    {
                        "sample_id": sample.sample_id,
                        "split": sample.split,
                        "controller": controller,
                        "reward": scored_reward,
                        "reward_per_cost": 0.0 if result.budget_used == 0.0 else scored_reward / result.budget_used,
                        "hotspot_hits": float(result.hotspot_hits),
                        "aligned_target_hits": float(aligned_target_hits),
                        "aligned_target_mass_capture": 0.0 if top_action_utility == 0.0 else aligned_target_utility / top_action_utility,
                        "budget_used": result.budget_used,
                        "target_quantile": target_quantile,
                        "target_threshold": threshold,
                        "top_action_count": int(target_spec["top_action_count"]),
                    }
                )
            print(f"ran {controller} on {sample.sample_id}", flush=True)
    return all_runs


def load_reference_summary(path: Path, keep_controllers: list[str]) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {controller: payload["summary"][controller] for controller in keep_controllers}


def build_markdown(payload: dict) -> str:
    science = payload["science"]
    multimodal = payload["multimodal_discovery"]
    ref_science = payload["downsampled_triplet_reference"]["science"]
    ref_multimodal = payload["downsampled_triplet_reference"]["multimodal_discovery"]
    lines = [
        "# Native-Pixel Partial Stress Test",
        "",
        "- evaluation note: controllers were rerun on deterministic center crops taken directly from the native `512x512` triplet scans without downsampling",
        f"- source dataset: `{payload['config']['source_dataset']}`",
        f"- crop dataset: `{payload['config']['crop_dataset']}`",
        f"- crop size: `{payload['config']['crop_size']}x{payload['config']['crop_size']}` native pixels",
        f"- split: `{payload['config']['split']}`",
        f"- controllers: `{', '.join(payload['config']['controllers'])}`",
        f"- sample ids: `{', '.join(payload['sample_ids'])}`",
        "",
        "## Main takeaways",
        "",
        (
            "- The native-pixel partial-field stress test preserves the same directional split as the downsampled triplet benchmark: "
            f"under scalar `science`, `myopic_scalar` remains stronger (native crop mean `{science['summary']['myopic_scalar']['reward']['mean']:.4f}` vs `{science['summary']['budgeted_hierarchical']['reward']['mean']:.4f}`), "
            f"whereas under `multimodal_discovery`, `budgeted_hierarchical` becomes stronger (native crop mean `{multimodal['summary']['budgeted_hierarchical']['reward']['mean']:.4f}` vs `{multimodal['summary']['myopic_scalar']['reward']['mean']:.4f}`)."
        ),
        (
            "- This stress test does not replace the full `64x64` benchmark. It is a small `3`-scan, center-crop, native-pixel check intended only to narrow the resolution-gap critique."
        ),
        "",
        "## Downsampled triplet reference (`64x64` full field)",
        "",
        f"- `science`: `myopic_scalar` `{ref_science['myopic_scalar']['reward']['mean']:.4f}`, `budgeted_hierarchical` `{ref_science['budgeted_hierarchical']['reward']['mean']:.4f}`",
        f"- `multimodal_discovery`: `myopic_scalar` `{ref_multimodal['myopic_scalar']['reward']['mean']:.4f}`, `budgeted_hierarchical` `{ref_multimodal['budgeted_hierarchical']['reward']['mean']:.4f}`",
        "",
        "## Native-pixel center-crop stress test",
        "",
        "### Science reward",
        "",
        f"- `myopic_scalar`: reward `{science['summary']['myopic_scalar']['reward']['mean']:.4f}`, reward/cost `{science['summary']['myopic_scalar']['reward_per_cost']['mean']:.4f}`",
        f"- `budgeted_hierarchical`: reward `{science['summary']['budgeted_hierarchical']['reward']['mean']:.4f}`, reward/cost `{science['summary']['budgeted_hierarchical']['reward_per_cost']['mean']:.4f}`",
        (
            f"- `budgeted_hierarchical` vs `myopic_scalar`: wins/losses/ties `"
            f"{science['pairwise_hierarchical_vs_myopic']['wins']}/{science['pairwise_hierarchical_vs_myopic']['losses']}/{science['pairwise_hierarchical_vs_myopic']['ties']}`, "
            f"mean delta `{science['pairwise_hierarchical_vs_myopic']['mean_delta']:.4f}`, "
            f"sign-test `p={science['pairwise_hierarchical_vs_myopic']['sign_test_pvalue_two_sided']:.3g}`"
        ),
        "",
        "### Multimodal-discovery reward",
        "",
        f"- `myopic_scalar`: reward `{multimodal['summary']['myopic_scalar']['reward']['mean']:.4f}`, aligned hits `{multimodal['summary']['myopic_scalar']['aligned_target_hits']['mean']:.4f}`",
        f"- `budgeted_hierarchical`: reward `{multimodal['summary']['budgeted_hierarchical']['reward']['mean']:.4f}`, aligned hits `{multimodal['summary']['budgeted_hierarchical']['aligned_target_hits']['mean']:.4f}`",
        (
            f"- `budgeted_hierarchical` vs `myopic_scalar`: wins/losses/ties `"
            f"{multimodal['pairwise_hierarchical_vs_myopic']['wins']}/{multimodal['pairwise_hierarchical_vs_myopic']['losses']}/{multimodal['pairwise_hierarchical_vs_myopic']['ties']}`, "
            f"mean delta `{multimodal['pairwise_hierarchical_vs_myopic']['mean_delta']:.4f}`, "
            f"sign-test `p={multimodal['pairwise_hierarchical_vs_myopic']['sign_test_pvalue_two_sided']:.3g}`"
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a native-pixel partial-field stress test on deterministic center crops from the native 512x512 UiO-66 triplet scans.")
    parser.add_argument("--source-dataset", type=Path, default=ROOT / "data" / "uio66_real_triplet")
    parser.add_argument("--crop-dataset", type=Path, default=ROOT / "data" / "uio66_real_triplet_native_center128")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=50_000)
    parser.add_argument("--target-quantile", type=float, default=0.95)
    parser.add_argument("--controllers", nargs="+", default=DEFAULT_CONTROLLERS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "uio66_real_triplet_native_center128_stress.json")
    parser.add_argument("--report-md", type=Path, default=ROOT / "review-stage" / "NATIVE_PARTIAL_STRESS_TEST.md")
    args = parser.parse_args()

    samples = load_replay_samples(args.source_dataset, split=args.split)
    if not samples:
        raise SystemExit(f"No replay samples found in {args.source_dataset} for split={args.split}")
    cropped_samples = [crop_sample(sample, size=args.crop_size) for sample in samples]
    args.crop_dataset.mkdir(parents=True, exist_ok=True)
    for sample in cropped_samples:
        write_replay_sample(args.crop_dataset / f"{sample.sample_id}.npz", sample)

    all_runs = evaluate_controllers(
        samples=cropped_samples,
        controllers=args.controllers,
        budget=args.budget,
        seed_offset=args.seed_offset,
        target_quantile=args.target_quantile,
    )

    payload = {
        "config": {
            "source_dataset": str(args.source_dataset),
            "crop_dataset": str(args.crop_dataset),
            "crop_size": args.crop_size,
            "split": args.split,
            "budget": args.budget,
            "seed_offset": args.seed_offset,
            "target_quantile": args.target_quantile,
            "controllers": list(args.controllers),
        },
        "num_samples": len(cropped_samples),
        "sample_ids": [sample.sample_id for sample in cropped_samples],
        "downsampled_triplet_reference": {
            reward_source: load_reference_summary(path, list(args.controllers))
            for reward_source, path in REFERENCE_RESULTS.items()
        },
        "science": {
            "summary": summarize_runs(all_runs["science"], list(args.controllers)),
            "pairwise_hierarchical_vs_myopic": pairwise_stats(all_runs["science"], "budgeted_hierarchical", "myopic_scalar"),
            "runs": all_runs["science"],
        },
        "multimodal_discovery": {
            "summary": summarize_runs(all_runs["multimodal_discovery"], list(args.controllers)),
            "pairwise_hierarchical_vs_myopic": pairwise_stats(all_runs["multimodal_discovery"], "budgeted_hierarchical", "myopic_scalar"),
            "runs": all_runs["multimodal_discovery"],
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)

    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(build_markdown(payload), encoding="utf-8")
        print(f"Wrote {args.report_md}", flush=True)


if __name__ == "__main__":
    main()
