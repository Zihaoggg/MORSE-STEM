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

from run_heldout_endpoint_alignment import (
    accumulate_event_maps,
    build_endpoint_maps,
    bootstrap_mean_ci95,
    exact_two_sided_sign_test,
    load_unique_samples,
    normalize_map,
    wilson_interval95,
)
from stem_autoexp.controllers import run_controller
from stem_autoexp.replay import DenseReplayEnv


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stdev": 0.0}
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def summarize_pairwise(target_values: list[float], reference_values: list[float], seed: int) -> dict[str, float | int | list[float]]:
    deltas = [target - reference for target, reference in zip(target_values, reference_values)]
    wins = sum(delta > 1e-9 for delta in deltas)
    losses = sum(delta < -1e-9 for delta in deltas)
    ties = len(deltas) - wins - losses
    effective_total = wins + losses
    return {
        "target_mean": statistics.fmean(target_values) if target_values else 0.0,
        "reference_mean": statistics.fmean(reference_values) if reference_values else 0.0,
        "mean_delta": statistics.fmean(deltas) if deltas else 0.0,
        "median_delta": statistics.median(deltas) if deltas else 0.0,
        "bootstrap_ci95_mean_delta": bootstrap_mean_ci95(deltas, seed=seed),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": 0.0 if effective_total == 0 else wins / effective_total,
        "win_rate_ci95": wilson_interval95(wins, effective_total),
        "sign_test_pvalue_two_sided": exact_two_sided_sign_test(wins, losses),
    }


def build_expert_endpoints(base_endpoints: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    dark_haadf = np.asarray(base_endpoints["dark_haadf_fraction"], dtype=np.float64)
    dark_balance = np.asarray(base_endpoints["dark_balance"], dtype=np.float64)
    total = np.asarray(base_endpoints["total"], dtype=np.float64)
    return {
        "total_intensity": normalize_map(total),
        "dark_consensus": normalize_map(np.sqrt(np.clip(dark_haadf, 0.0, None) * np.clip(dark_balance, 0.0, None))),
    }


def endpoint_metrics(endpoint_map: np.ndarray, expensive_coords: list[tuple[int, int]], budget_used: float, top_fraction: float) -> dict[str, float | int]:
    flat = endpoint_map.reshape(-1)
    top_count = max(1, int(round(top_fraction * flat.size)))
    threshold = float(np.quantile(flat, 1.0 - top_fraction))
    top_utility = float(flat[flat >= threshold].sum())

    if not expensive_coords:
        return {
            "endpoint_capture": 0.0,
            "endpoint_capture_per_cost": 0.0,
            "endpoint_top_hits": 0,
            "endpoint_mass_capture": 0.0,
            "unique_expensive_locations": 0,
            "endpoint_threshold": threshold,
            "endpoint_top_count": int(top_count),
        }

    values = [float(endpoint_map[x, y]) for x, y in expensive_coords]
    capture = float(sum(values))
    top_hits = int(sum(value >= threshold for value in values))
    return {
        "endpoint_capture": capture,
        "endpoint_capture_per_cost": 0.0 if budget_used == 0.0 else capture / budget_used,
        "endpoint_top_hits": top_hits,
        "endpoint_mass_capture": 0.0 if top_utility == 0.0 else capture / top_utility,
        "unique_expensive_locations": len(expensive_coords),
        "endpoint_threshold": threshold,
        "endpoint_top_count": int(top_count),
    }


def summarize_runs(runs: list[dict], controllers: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    metrics = [
        "endpoint_capture",
        "endpoint_capture_per_cost",
        "endpoint_top_hits",
        "endpoint_mass_capture",
        "unique_expensive_locations",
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


def pairwise_stats(runs: list[dict], target: str, reference: str, metric: str) -> dict[str, float | int | list[float]]:
    target_rows = {row["sample_id"]: row for row in runs if row["controller"] == target}
    reference_rows = {row["sample_id"]: row for row in runs if row["controller"] == reference}
    common_ids = sorted(set(target_rows) & set(reference_rows))
    target_values = [float(target_rows[sample_id][metric]) for sample_id in common_ids]
    reference_values = [float(reference_rows[sample_id][metric]) for sample_id in common_ids]
    return {
        "target": target,
        "reference": reference,
        "metric": metric,
        "num_samples": len(common_ids),
        **summarize_pairwise(target_values, reference_values, seed=1234 + len(common_ids)),
    }


def build_markdown(payload: dict) -> str:
    endpoint_order = payload["endpoint_order"]
    lines = [
        "# Expert-Defined Endpoint Policy Evaluation",
        "",
        "- evaluation note: controller episodes were rerun on the 13-scan subset union and scored against held-out detector endpoints reconstructed directly from the raw sparse event streams",
        "- endpoint note: `dark_consensus` is a hand-specified conjunction of held-out `dark_haadf_fraction` and `dark_balance`, intended as a microscopy-motivated dark/disagreement discovery target that is external to the replay reward implementation",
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

    for endpoint_name in endpoint_order:
        endpoint = payload["endpoints"][endpoint_name]
        pair = endpoint["pairwise_hierarchical_vs_myopic"]
        best = endpoint["best_controller"]
        lines.append(
            f"- `{endpoint_name}`: best controller `{best}`; `budgeted_hierarchical` vs `myopic_scalar` mean delta on `endpoint_capture_per_cost` `{pair['mean_delta']:.4f}` with wins/losses/ties `{pair['wins']}/{pair['losses']}/{pair['ties']}`."
        )
    lines.extend(["", "## Endpoint summaries", ""])

    for endpoint_name in endpoint_order:
        endpoint = payload["endpoints"][endpoint_name]
        lines.extend([f"### {endpoint_name}", ""])
        for controller in payload["config"]["controllers"]:
            summary = endpoint["summary"][controller]
            lines.append(
                f"- `{controller}`: endpoint/cost `{summary['endpoint_capture_per_cost']['mean']:.4f}`, top hits `{summary['endpoint_top_hits']['mean']:.4f}`, mass capture `{summary['endpoint_mass_capture']['mean']:.4f}`"
            )
        pair = endpoint["pairwise_hierarchical_vs_myopic"]
        greedy_pair = endpoint["pairwise_hierarchical_vs_greedy"]
        lines.extend(
            [
                (
                    f"- `budgeted_hierarchical` vs `myopic_scalar`: mean delta `{pair['mean_delta']:.4f}` "
                    f"(95% bootstrap CI `{pair['bootstrap_ci95_mean_delta'][0]:.4f}` to `{pair['bootstrap_ci95_mean_delta'][1]:.4f}`), "
                    f"wins/losses/ties `{pair['wins']}/{pair['losses']}/{pair['ties']}`, sign-test `p={pair['sign_test_pvalue_two_sided']:.3g}`"
                ),
                (
                    f"- `budgeted_hierarchical` vs `greedy_multimodal`: mean delta `{greedy_pair['mean_delta']:.4f}`, "
                    f"wins/losses/ties `{greedy_pair['wins']}/{greedy_pair['losses']}/{greedy_pair['ties']}`, sign-test `p={greedy_pair['sign_test_pvalue_two_sided']:.3g}`"
                ),
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate controller episodes against expert-defined held-out detector endpoints.")
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=50_000)
    parser.add_argument("--top-fraction", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "uio66_subset13_expert_endpoint_policy_eval.json")
    parser.add_argument("--report-md", type=Path, default=ROOT / "review-stage" / "EXPERT_ENDPOINT_POLICY_EVAL.md")
    parser.add_argument("--progress-every", type=int, default=0)
    args = parser.parse_args()

    controllers = ["myopic_scalar", "safe_conformal", "greedy_multimodal", "budgeted_hierarchical"]
    samples = load_unique_samples(args.datasets, split=args.split)
    if not samples:
        raise SystemExit("No replay samples found for the requested datasets and split.")

    payload = {
        "config": {
            "zip_path": str(args.zip_path),
            "datasets": [str(path) for path in args.datasets],
            "split": args.split,
            "budget": args.budget,
            "seed_offset": args.seed_offset,
            "top_fraction": args.top_fraction,
            "controllers": controllers,
        },
        "num_samples": len(samples),
        "sample_ids": [sample.sample_id for sample in samples],
        "endpoint_order": ["total_intensity", "dark_consensus"],
        "per_scan": [],
        "endpoints": {},
    }

    endpoint_runs = {name: [] for name in payload["endpoint_order"]}

    zip_file = zipfile.ZipFile(args.zip_path)
    try:
        for sample_idx, sample in enumerate(samples):
            source_file = str(sample.metadata.get("source_file", ""))
            if not source_file:
                raise SystemExit(f"Missing source_file metadata for {sample.sample_id}")
            print(f"Processing {sample.sample_id} from {source_file}", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"expert_endpoint_{sample.sample_id}_") as tmpdir:
                extracted_path = Path(tmpdir) / Path(source_file).name
                with zip_file.open(source_file) as src, extracted_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                event_maps = accumulate_event_maps(extracted_path, progress_every=args.progress_every)

            base_endpoints = build_endpoint_maps(sample, event_maps)
            expert_endpoints = build_expert_endpoints(base_endpoints)
            scan_row = {"sample_id": sample.sample_id, "source_file": source_file, "endpoints": {}}

            for controller in controllers:
                env = DenseReplayEnv(sample)
                result = run_controller(controller, env=env, budget=args.budget, seed=args.seed_offset + sample_idx)
                expensive_coords = sorted({(obs.x, obs.y) for obs in result.observations if obs.mode != "scout"})
                for endpoint_name, endpoint_map in expert_endpoints.items():
                    metrics = endpoint_metrics(endpoint_map, expensive_coords, result.budget_used, args.top_fraction)
                    row = {
                        "sample_id": sample.sample_id,
                        "split": sample.split,
                        "controller": controller,
                        "budget_used": result.budget_used,
                        **metrics,
                    }
                    endpoint_runs[endpoint_name].append(row)
                    scan_row["endpoints"].setdefault(endpoint_name, {})[controller] = row
            payload["per_scan"].append(scan_row)
    finally:
        zip_file.close()

    for endpoint_idx, endpoint_name in enumerate(payload["endpoint_order"]):
        runs = endpoint_runs[endpoint_name]
        summary = summarize_runs(runs, controllers)
        best_controller = max(controllers, key=lambda controller: summary[controller]["endpoint_capture_per_cost"]["mean"])
        payload["endpoints"][endpoint_name] = {
            "summary": summary,
            "best_controller": best_controller,
            "runs": runs,
            "pairwise_hierarchical_vs_myopic": pairwise_stats(runs, "budgeted_hierarchical", "myopic_scalar", "endpoint_capture_per_cost"),
            "pairwise_hierarchical_vs_greedy": pairwise_stats(runs, "budgeted_hierarchical", "greedy_multimodal", "endpoint_capture_per_cost"),
            "pairwise_greedy_vs_myopic": pairwise_stats(runs, "greedy_multimodal", "myopic_scalar", "endpoint_capture_per_cost"),
        }
        # stable but explicit seed use per endpoint bucket for any future extension
        payload["endpoints"][endpoint_name]["endpoint_index"] = endpoint_idx

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)

    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(build_markdown(payload), encoding="utf-8")
        print(f"Wrote {args.report_md}", flush=True)


if __name__ == "__main__":
    main()
