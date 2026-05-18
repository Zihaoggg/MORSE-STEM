from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.benchmark import _reward_for_observation, _target_spec
from stem_autoexp.controllers import run_controller
from stem_autoexp.replay import DenseReplayEnv, load_replay_samples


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


def load_runs(path: Path, keep_controllers: list[str]) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [dict(row) for row in payload["runs"] if row["controller"] in keep_controllers]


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


def evaluate_greedy(samples: list, budget: float, seed_offset: int, target_quantile: float) -> dict[str, list[dict]]:
    reward_sources = ["science", "multimodal_discovery"]
    all_runs = {reward_source: [] for reward_source in reward_sources}

    for sample_idx, sample in enumerate(samples):
        target_specs = {
            reward_source: _target_spec(sample, reward_source=reward_source, target_quantile=target_quantile)
            for reward_source in reward_sources
        }
        env = DenseReplayEnv(sample)
        result = run_controller(
            "greedy_multimodal",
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
                    "controller": "greedy_multimodal",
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
        print(f"ran greedy_multimodal on {sample.sample_id}", flush=True)
    return all_runs


def build_markdown(payload: dict) -> str:
    science = payload["science"]
    multimodal = payload["multimodal_discovery"]
    lines = [
        "# Full-69 Greedy Multimodal Baseline Supplement",
        "",
        "- evaluation note: `greedy_multimodal` was run on the full 69-scan `64x64` benchmark and merged with the archived three-controller full-benchmark outputs",
        f"- dataset: `{payload['config']['dataset']}`",
        f"- split: `{payload['config']['split']}`",
        f"- unique samples: `{payload['num_samples']}`",
        "",
        "## Main takeaways",
        "",
        (
            "- On the full 69-scan benchmark, `greedy_multimodal` is again materially stronger than the scalar-first baselines under `multimodal_discovery`, "
            f"reaching mean reward `{multimodal['summary']['greedy_multimodal']['reward']['mean']:.4f}` versus "
            f"`{multimodal['summary']['myopic_scalar']['reward']['mean']:.4f}` for `myopic_scalar` and "
            f"`{multimodal['summary']['safe_conformal']['reward']['mean']:.4f}` for `safe_conformal`."
        ),
        (
            "- The stronger baseline still remains below `budgeted_hierarchical` under `multimodal_discovery`, with mean reward "
            f"`{multimodal['summary']['budgeted_hierarchical']['reward']['mean']:.4f}` and pairwise delta "
            f"`{multimodal['pairwise_hierarchical_vs_greedy']['mean_delta']:.4f}` over `greedy_multimodal`."
        ),
        (
            "- Under scalar `science` reward, `greedy_multimodal` remains below the scalar baseline, reaching mean reward "
            f"`{science['summary']['greedy_multimodal']['reward']['mean']:.4f}` versus "
            f"`{science['summary']['myopic_scalar']['reward']['mean']:.4f}` for `myopic_scalar`."
        ),
        "",
        "## Science reward",
        "",
    ]
    for controller in payload["config"]["controllers"]:
        lines.append(
            f"- `{controller}`: reward `{science['summary'][controller]['reward']['mean']:.4f}`, reward/cost `{science['summary'][controller]['reward_per_cost']['mean']:.4f}`"
        )
    lines.extend(
        [
            (
                f"- `greedy_multimodal` vs `myopic_scalar`: wins/losses/ties `"
                f"{science['pairwise_greedy_vs_myopic']['wins']}/{science['pairwise_greedy_vs_myopic']['losses']}/{science['pairwise_greedy_vs_myopic']['ties']}`, "
                f"mean delta `{science['pairwise_greedy_vs_myopic']['mean_delta']:.4f}`, "
                f"sign-test `p={science['pairwise_greedy_vs_myopic']['sign_test_pvalue_two_sided']:.3g}`"
            ),
            (
                f"- `budgeted_hierarchical` vs `greedy_multimodal`: wins/losses/ties `"
                f"{science['pairwise_hierarchical_vs_greedy']['wins']}/{science['pairwise_hierarchical_vs_greedy']['losses']}/{science['pairwise_hierarchical_vs_greedy']['ties']}`, "
                f"mean delta `{science['pairwise_hierarchical_vs_greedy']['mean_delta']:.4f}`, "
                f"sign-test `p={science['pairwise_hierarchical_vs_greedy']['sign_test_pvalue_two_sided']:.3g}`"
            ),
            "",
            "## Multimodal-discovery reward",
            "",
        ]
    )
    for controller in payload["config"]["controllers"]:
        lines.append(
            f"- `{controller}`: reward `{multimodal['summary'][controller]['reward']['mean']:.4f}`, reward/cost `{multimodal['summary'][controller]['reward_per_cost']['mean']:.4f}`, aligned hits `{multimodal['summary'][controller]['aligned_target_hits']['mean']:.4f}`"
        )
    lines.extend(
        [
            (
                f"- `greedy_multimodal` vs `myopic_scalar`: wins/losses/ties `"
                f"{multimodal['pairwise_greedy_vs_myopic']['wins']}/{multimodal['pairwise_greedy_vs_myopic']['losses']}/{multimodal['pairwise_greedy_vs_myopic']['ties']}`, "
                f"mean delta `{multimodal['pairwise_greedy_vs_myopic']['mean_delta']:.4f}`, "
                f"sign-test `p={multimodal['pairwise_greedy_vs_myopic']['sign_test_pvalue_two_sided']:.3g}`"
            ),
            (
                f"- `budgeted_hierarchical` vs `greedy_multimodal`: wins/losses/ties `"
                f"{multimodal['pairwise_hierarchical_vs_greedy']['wins']}/{multimodal['pairwise_hierarchical_vs_greedy']['losses']}/{multimodal['pairwise_hierarchical_vs_greedy']['ties']}`, "
                f"mean delta `{multimodal['pairwise_hierarchical_vs_greedy']['mean_delta']:.4f}`, "
                f"sign-test `p={multimodal['pairwise_hierarchical_vs_greedy']['sign_test_pvalue_two_sided']:.3g}`"
            ),
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run greedy_multimodal on the full 69-scan benchmark and merge it with archived three-controller full-benchmark outputs.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--existing-science", type=Path, required=True)
    parser.add_argument("--existing-multimodal", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=50_000)
    parser.add_argument("--target-quantile", type=float, default=0.95)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "uio66_real_all_64_greedy_baseline.json")
    parser.add_argument("--report-md", type=Path)
    args = parser.parse_args()

    controllers = ["myopic_scalar", "safe_conformal", "greedy_multimodal", "budgeted_hierarchical"]
    keep_existing = ["myopic_scalar", "safe_conformal", "budgeted_hierarchical"]
    samples = load_replay_samples(args.dataset, split=args.split)
    if not samples:
        raise SystemExit(f"No replay samples found in {args.dataset} for split={args.split}")

    print(f"Loaded {len(samples)} samples", flush=True)
    greedy_runs = evaluate_greedy(
        samples=samples,
        budget=args.budget,
        seed_offset=args.seed_offset,
        target_quantile=args.target_quantile,
    )

    science_runs = load_runs(args.existing_science, keep_existing) + greedy_runs["science"]
    multimodal_runs = load_runs(args.existing_multimodal, keep_existing) + greedy_runs["multimodal_discovery"]

    payload = {
        "config": {
            "dataset": str(args.dataset),
            "existing_science": str(args.existing_science),
            "existing_multimodal": str(args.existing_multimodal),
            "split": args.split,
            "budget": args.budget,
            "seed_offset": args.seed_offset,
            "target_quantile": args.target_quantile,
            "controllers": controllers,
        },
        "num_samples": len(samples),
        "sample_ids": [sample.sample_id for sample in samples],
        "science": {
            "summary": summarize_runs(science_runs, controllers),
            "pairwise_greedy_vs_myopic": pairwise_stats(science_runs, "greedy_multimodal", "myopic_scalar"),
            "pairwise_hierarchical_vs_greedy": pairwise_stats(science_runs, "budgeted_hierarchical", "greedy_multimodal"),
            "runs": science_runs,
        },
        "multimodal_discovery": {
            "summary": summarize_runs(multimodal_runs, controllers),
            "pairwise_greedy_vs_myopic": pairwise_stats(multimodal_runs, "greedy_multimodal", "myopic_scalar"),
            "pairwise_hierarchical_vs_greedy": pairwise_stats(multimodal_runs, "budgeted_hierarchical", "greedy_multimodal"),
            "runs": multimodal_runs,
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
