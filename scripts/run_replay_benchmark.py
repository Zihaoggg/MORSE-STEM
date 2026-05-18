from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.benchmark import benchmark_replay_samples
from stem_autoexp.replay import load_replay_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark automated STEM controllers on dense replay data.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=50_000)
    parser.add_argument(
        "--reward-source",
        choices=["observed", "science", "multimodal_discovery"],
        default="observed",
    )
    parser.add_argument("--target-quantile", type=float, default=0.95)
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=[
            "raster_budgeted",
            "random",
            "myopic_scalar",
            "safe_conformal",
            "budgeted_hierarchical",
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "dense_replay_baselines.json",
    )
    args = parser.parse_args()

    samples = load_replay_samples(args.dataset, split=args.split)
    if not samples:
        raise SystemExit(f"No replay samples found in {args.dataset} for split={args.split}")

    payload = {
        "config": {
            "dataset": str(args.dataset),
            "split": args.split,
            "budget": args.budget,
            "controllers": args.controllers,
            "reward_source": args.reward_source,
            "target_quantile": args.target_quantile,
        },
        **benchmark_replay_samples(
            samples=samples,
            budget=args.budget,
            controllers=args.controllers,
            seed_offset=args.seed_offset,
            reward_source=args.reward_source,
            target_quantile=args.target_quantile,
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    hit_metric = "aligned_target_hits" if args.reward_source == "multimodal_discovery" else "hotspot_hits"
    for controller in args.controllers:
        row = payload["summary"][controller]
        print(
            f"{controller:24s} reward={row['reward']['mean']:6.2f} "
            f"{hit_metric}={row[hit_metric]['mean']:5.2f} "
            f"rpc={row['reward_per_cost']['mean']:5.3f} "
            f"best={controller == payload['best_controller']}"
        )
    print(
        f"\nBest controller: {payload['best_controller']} "
        f"(vs {payload['baseline_controller']}: {payload['improvement_vs_baseline_percent']:+.2f}%)"
    )
    print(f"Wrote replay benchmark to {args.output}")


if __name__ == "__main__":
    main()
