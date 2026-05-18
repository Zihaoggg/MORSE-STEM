from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.controllers import run_controller
from stem_autoexp.simulator import SyntheticStemEnv


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stdev": 0.0}
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a synthetic pilot for automated STEM control.")
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--budget", type=float, default=220.0)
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
        default=ROOT / "pilot-stage" / "synthetic_pilot_results.json",
    )
    args = parser.parse_args()

    records: dict[str, dict[str, list[float] | dict[str, float]]] = {}
    detailed_runs = []
    for controller in args.controllers:
        records[controller] = {"reward": [], "hotspot_hits": [], "budget_used": []}

    for seed in range(args.seeds):
        for controller in args.controllers:
            env = SyntheticStemEnv(size=args.size, seed=seed)
            result = run_controller(controller, env=env, budget=args.budget, seed=seed + 10_000)
            records[controller]["reward"].append(result.total_reward)
            records[controller]["hotspot_hits"].append(float(result.hotspot_hits))
            records[controller]["budget_used"].append(result.budget_used)
            detailed_runs.append(
                {
                    "seed": seed,
                    "controller": controller,
                    "reward": result.total_reward,
                    "hotspot_hits": result.hotspot_hits,
                    "budget_used": result.budget_used,
                    "scout_count": result.scout_count,
                    "hrstem_count": result.hrstem_count,
                    "spectrum_count": result.spectrum_count,
                }
            )

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for controller, metrics in records.items():
        summary[controller] = {
            "reward": summarize(metrics["reward"]),
            "hotspot_hits": summarize(metrics["hotspot_hits"]),
            "budget_used": summarize(metrics["budget_used"]),
        }

    best = max(summary.items(), key=lambda item: item[1]["reward"]["mean"])
    payload = {
        "config": {
            "seeds": args.seeds,
            "size": args.size,
            "budget": args.budget,
            "controllers": args.controllers,
        },
        "summary": summary,
        "best_controller": best[0],
        "runs": detailed_runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for controller in args.controllers:
        controller_summary = summary[controller]
        reward_mean = controller_summary["reward"]["mean"]
        hit_mean = controller_summary["hotspot_hits"]["mean"]
        print(
            f"{controller:24s} reward={reward_mean:6.2f} "
            f"hotspot_hits={hit_mean:5.2f} best={controller == best[0]}"
        )
    print(f"\nWrote results to {args.output}")


if __name__ == "__main__":
    main()
