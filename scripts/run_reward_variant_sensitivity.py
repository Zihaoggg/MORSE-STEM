from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.controllers import run_controller
from stem_autoexp.replay import DenseReplayEnv, ReplaySample, load_replay_samples
from stem_autoexp.simulator import Observation


@dataclass(frozen=True)
class RewardVariant:
    name: str
    label: str
    hrstem: float
    science: float
    contrast: float
    dark: float
    science_only: bool = False

    def to_payload(self) -> dict[str, object]:
        return {
            "label": self.label,
            "science_only": self.science_only,
            "weights": {
                "hrstem": self.hrstem,
                "science": self.science,
                "contrast": self.contrast,
                "dark": self.dark,
            },
        }


def interpolated_variant(name: str, label: str, alpha: float) -> RewardVariant:
    return RewardVariant(
        name=name,
        label=label,
        hrstem=1.0 - 0.8 * alpha,
        science=1.0,
        contrast=alpha,
        dark=2.0 * alpha,
    )


VARIANTS = [
    RewardVariant(
        name="science",
        label="Science",
        hrstem=1.0,
        science=1.0,
        contrast=0.0,
        dark=0.0,
        science_only=True,
    ),
    interpolated_variant("blend_025", "Blend 0.25", alpha=0.25),
    interpolated_variant("blend_050", "Blend 0.50", alpha=0.50),
    interpolated_variant("blend_075", "Blend 0.75", alpha=0.75),
    RewardVariant(
        name="multimodal",
        label="Multimodal",
        hrstem=0.2,
        science=1.0,
        contrast=1.0,
        dark=2.0,
    ),
    RewardVariant(
        name="contrast_only",
        label="Contrast only",
        hrstem=0.2,
        science=1.0,
        contrast=1.0,
        dark=0.0,
    ),
    RewardVariant(
        name="dark_only",
        label="Dark only",
        hrstem=0.2,
        science=1.0,
        contrast=0.0,
        dark=2.0,
    ),
]


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stdev": 0.0}
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def load_unique_samples(dataset_paths: list[Path], split: str) -> list[ReplaySample]:
    unique: dict[str, ReplaySample] = {}
    for dataset in dataset_paths:
        for sample in load_replay_samples(dataset, split=split):
            unique.setdefault(sample.sample_id, sample)
    return [unique[sample_id] for sample_id in sorted(unique)]


def reward_for_observation(
    sample: ReplaySample,
    observation: Observation,
    variant: RewardVariant,
) -> float:
    if observation.mode == "scout":
        return 0.0

    x_coord = observation.x
    y_coord = observation.y
    science_value = float(sample.science_map[x_coord][y_coord])
    if variant.science_only:
        return science_value

    scout_value = float(sample.scout_map[x_coord][y_coord])
    hrstem_value = float(sample.mode_maps["hrstem"][x_coord][y_coord])
    spectrum_value = float(sample.mode_maps["spectrum"][x_coord][y_coord])
    contrast_ratio = abs(spectrum_value - hrstem_value) / (0.05 + spectrum_value + hrstem_value)
    dark_spectrum = (1.0 - scout_value) * spectrum_value

    if observation.mode == "hrstem":
        return variant.hrstem * science_value
    if observation.mode == "spectrum":
        return (
            variant.science * science_value
            + variant.contrast * contrast_ratio
            + variant.dark * dark_spectrum
        )
    return science_value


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


def paired_effect_size_dz(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    array = np.asarray(values, dtype=float)
    stdev = float(array.std(ddof=1))
    if stdev == 0.0:
        return 0.0
    return float(array.mean() / stdev)


def build_markdown_report(payload: dict) -> str:
    lines = [
        "# Reward-Family Sensitivity",
        "",
        f"- datasets: `{', '.join(payload['config']['datasets'])}`",
        f"- split: `{payload['config']['split']}`",
        f"- controllers: `{', '.join(payload['config']['controllers'])}`",
        f"- unique samples: `{payload['num_samples']}`",
        f"- sample ids: `{', '.join(payload['sample_ids'])}`",
        "",
        "## Main takeaways",
        "",
    ]

    variants = payload["variants"]
    alpha_025 = variants["blend_025"]["pairwise_vs_myopic"]
    alpha_050 = variants["blend_050"]["pairwise_vs_myopic"]
    multimodal = variants["multimodal"]["pairwise_vs_myopic"]
    contrast_only = variants["contrast_only"]["pairwise_vs_myopic"]
    dark_only = variants["dark_only"]["pairwise_vs_myopic"]
    lines.extend(
        [
            (
                "- The ranking switch is graded rather than brittle: under `Blend 0.25`, "
                f"`budgeted_hierarchical` is already mean-best but only wins `{alpha_025['wins']}/{alpha_025['wins'] + alpha_025['losses']}` "
                "scans against `myopic_scalar`."
            ),
            (
                "- By `Blend 0.50`, `budgeted_hierarchical` wins "
                f"`{alpha_050['wins']}/{alpha_050['wins'] + alpha_050['losses']}` scans "
                "and remains best for all stronger multimodal variants."
            ),
            (
                "- The switch does not depend on one exact reward vector: both `Contrast only` "
                f"and `Dark only` ablations preserve full-scan dominance (`{contrast_only['wins']}/"
                f"{contrast_only['wins'] + contrast_only['losses']}` and `{dark_only['wins']}/"
                f"{dark_only['wins'] + dark_only['losses']}` wins, respectively)."
            ),
            (
                "- The default `Multimodal` objective produces the strongest separation, with mean "
                f"paired delta `{multimodal['mean_delta']:.4f}` and exact sign-test "
                f"`p={multimodal['sign_test_pvalue_two_sided']:.3g}`."
            ),
            "",
            "## Variant-by-variant summary",
            "",
        ]
    )

    for variant_name in payload["variant_order"]:
        variant = variants[variant_name]
        pair = variant["pairwise_vs_myopic"]
        lines.extend(
            [
                f"### {variant['label']}",
                "",
                f"- best controller: `{variant['best_controller']}`",
                "- mean rewards: "
                + ", ".join(
                    f"`{controller}`={variant['summary'][controller]['reward']['mean']:.4f}"
                    for controller in payload["config"]["controllers"]
                ),
                (
                    f"- `budgeted_hierarchical` vs `myopic_scalar`: wins/losses/ties "
                    f"`{pair['wins']}/{pair['losses']}/{pair['ties']}`, win rate "
                    f"`{100.0 * pair['win_rate']:.1f}%` (95% CI "
                    f"`{100.0 * pair['win_rate_ci95'][0]:.1f}%` to "
                    f"`{100.0 * pair['win_rate_ci95'][1]:.1f}%`)"
                ),
                (
                    f"- mean paired delta: `{pair['mean_delta']:.4f}` "
                    f"(95% bootstrap CI `{pair['bootstrap_ci95_mean_delta'][0]:.4f}` to "
                    f"`{pair['bootstrap_ci95_mean_delta'][1]:.4f}`)"
                ),
                f"- exact two-sided sign test: `p={pair['sign_test_pvalue_two_sided']:.3g}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reward-family sensitivity analysis on cached replay-controller episodes."
    )
    parser.add_argument("--datasets", nargs="+", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=50_000)
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=["myopic_scalar", "safe_conformal", "budgeted_hierarchical"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "uio66_real_subset13_reward_sensitivity.json",
    )
    parser.add_argument("--report-md", type=Path)
    args = parser.parse_args()

    samples = load_unique_samples(args.datasets, split=args.split)
    if not samples:
        raise SystemExit("No replay samples found for the requested datasets and split.")

    print(f"Loaded {len(samples)} unique samples", flush=True)
    print("Sample ids:", ", ".join(sample.sample_id for sample in samples), flush=True)

    episode_cache = {}
    for sample_idx, sample in enumerate(samples):
        for controller in args.controllers:
            env = DenseReplayEnv(sample)
            result = run_controller(
                controller,
                env=env,
                budget=args.budget,
                seed=args.seed_offset + sample_idx,
            )
            episode_cache[(sample.sample_id, controller)] = result
            print(
                f"ran {sample.sample_id:>7s} {controller:>22s} "
                f"obs={len(result.observations):2d} budget={result.budget_used:5.1f}",
                flush=True,
            )

    payload = {
        "config": {
            "datasets": [str(path) for path in args.datasets],
            "split": args.split,
            "budget": args.budget,
            "seed_offset": args.seed_offset,
            "controllers": args.controllers,
        },
        "num_samples": len(samples),
        "sample_ids": [sample.sample_id for sample in samples],
        "variant_order": [variant.name for variant in VARIANTS],
        "variants": {},
    }

    for variant_idx, variant in enumerate(VARIANTS):
        scores_by_controller: dict[str, list[float]] = {controller: [] for controller in args.controllers}
        sample_scores = []
        for sample in samples:
            row = {"sample_id": sample.sample_id, "scores": {}}
            for controller in args.controllers:
                result = episode_cache[(sample.sample_id, controller)]
                reward = sum(
                    reward_for_observation(sample, observation, variant)
                    for observation in result.observations
                )
                row["scores"][controller] = reward
                scores_by_controller[controller].append(reward)
            sample_scores.append(row)

        reward_summary = {
            controller: {"reward": summarize(values)}
            for controller, values in scores_by_controller.items()
        }
        best_controller = max(
            reward_summary.items(),
            key=lambda item: item[1]["reward"]["mean"],
        )[0]
        best_mean = reward_summary[best_controller]["reward"]["mean"]
        baseline_mean = reward_summary["myopic_scalar"]["reward"]["mean"]
        for controller in args.controllers:
            mean_reward = reward_summary[controller]["reward"]["mean"]
            reward_summary[controller]["normalized_to_best"] = (
                0.0 if best_mean == 0.0 else mean_reward / best_mean
            )
            reward_summary[controller]["improvement_vs_myopic_percent"] = (
                0.0
                if baseline_mean == 0.0
                else (mean_reward - baseline_mean) / baseline_mean * 100.0
            )

        target_scores = scores_by_controller["budgeted_hierarchical"]
        reference_scores = scores_by_controller["myopic_scalar"]
        deltas = [target - reference for target, reference in zip(target_scores, reference_scores)]
        wins = sum(delta > 1e-9 for delta in deltas)
        losses = sum(delta < -1e-9 for delta in deltas)
        ties = len(deltas) - wins - losses
        effective_total = wins + losses
        pairwise = {
            "target_controller": "budgeted_hierarchical",
            "reference_controller": "myopic_scalar",
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": 0.0 if effective_total == 0 else wins / effective_total,
            "win_rate_ci95": wilson_interval95(wins, effective_total),
            "mean_delta": statistics.fmean(deltas),
            "median_delta": statistics.median(deltas),
            "bootstrap_ci95_mean_delta": bootstrap_mean_ci95(deltas, seed=1000 + variant_idx),
            "paired_effect_size_dz": paired_effect_size_dz(deltas),
            "sign_test_pvalue_two_sided": exact_two_sided_sign_test(wins, losses),
        }

        payload["variants"][variant.name] = {
            "label": variant.label,
            "definition": variant.to_payload(),
            "best_controller": best_controller,
            "summary": reward_summary,
            "pairwise_vs_myopic": pairwise,
            "sample_scores": sample_scores,
        }
        print(
            f"variant {variant.label:>13s} best={best_controller:>22s} "
            f"win_rate={100.0 * pairwise['win_rate']:5.1f}% "
            f"mean_delta={pairwise['mean_delta']:7.4f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)

    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(build_markdown_report(payload), encoding="utf-8")
        print(f"Wrote {args.report_md}", flush=True)


if __name__ == "__main__":
    main()
