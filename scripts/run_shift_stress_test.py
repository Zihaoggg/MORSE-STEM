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
    parser = argparse.ArgumentParser(description="Compare automated STEM controllers across train/test replay splits.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed-offset", type=int, default=70_000)
    parser.add_argument("--reward-source", choices=["observed", "science"], default="observed")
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
        default=ROOT / "results" / "shift_guardrail.json",
    )
    args = parser.parse_args()

    train_samples = load_replay_samples(args.dataset, split=args.train_split)
    test_samples = load_replay_samples(args.dataset, split=args.test_split)
    if not train_samples or not test_samples:
        raise SystemExit("Both train and test splits must be present for a shift stress test.")

    train_payload = benchmark_replay_samples(
        samples=train_samples,
        budget=args.budget,
        controllers=args.controllers,
        seed_offset=args.seed_offset,
        reward_source=args.reward_source,
    )
    test_payload = benchmark_replay_samples(
        samples=test_samples,
        budget=args.budget,
        controllers=args.controllers,
        seed_offset=args.seed_offset + 10_000,
        reward_source=args.reward_source,
    )

    robustness = {}
    for controller in args.controllers:
        train_reward = train_payload["summary"][controller]["reward"]["mean"]
        test_reward = test_payload["summary"][controller]["reward"]["mean"]
        train_hits = train_payload["summary"][controller]["hotspot_hits"]["mean"]
        test_hits = test_payload["summary"][controller]["hotspot_hits"]["mean"]
        robustness[controller] = {
            "reward_drop": train_reward - test_reward,
            "reward_drop_percent": 0.0 if train_reward == 0 else (train_reward - test_reward) / train_reward * 100.0,
            "hotspot_hit_drop": train_hits - test_hits,
        }

    payload = {
        "config": {
            "dataset": str(args.dataset),
            "train_split": args.train_split,
            "test_split": args.test_split,
            "budget": args.budget,
            "controllers": args.controllers,
            "reward_source": args.reward_source,
        },
        "train": train_payload,
        "test": test_payload,
        "robustness": robustness,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for controller in args.controllers:
        delta = robustness[controller]["reward_drop_percent"]
        print(f"{controller:24s} test_reward={test_payload['summary'][controller]['reward']['mean']:6.2f} drop={delta:6.2f}%")
    print(f"\nWrote shift stress report to {args.output}")


if __name__ == "__main__":
    main()
