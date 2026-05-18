from __future__ import annotations

from collections.abc import Sequence
import statistics

import numpy as np

from .controllers import run_controller
from .replay import DenseReplayEnv, ReplaySample
from .simulator import Observation


def summarize(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stdev": 0.0}
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _reward_for_observation(
    sample: ReplaySample,
    observation: Observation,
    reward_source: str,
) -> float:
    if observation.mode == "scout":
        return 0.0

    x_coord = observation.x
    y_coord = observation.y

    if reward_source == "science":
        return float(observation.science_value)

    if reward_source == "multimodal_discovery":
        base_science = float(sample.science_map[x_coord][y_coord])
        scout_value = float(sample.scout_map[x_coord][y_coord])
        hrstem_value = float(sample.mode_maps["hrstem"][x_coord][y_coord])
        spectrum_value = float(sample.mode_maps["spectrum"][x_coord][y_coord])
        contrast_ratio = abs(spectrum_value - hrstem_value) / (0.05 + spectrum_value + hrstem_value)
        dark_spectrum = (1.0 - scout_value) * spectrum_value

        if observation.mode == "hrstem":
            return 0.2 * base_science
        if observation.mode == "spectrum":
            return base_science + contrast_ratio + 2.0 * dark_spectrum
        return base_science

    raise ValueError(f"unsupported reward_source: {reward_source}")


def _mode_reward_map(sample: ReplaySample, reward_source: str, mode: str) -> np.ndarray:
    science_map = np.asarray(sample.science_map, dtype=float)
    if reward_source == "science":
        return science_map
    if reward_source == "observed":
        return np.asarray(sample.mode_maps[mode], dtype=float)
    if reward_source == "multimodal_discovery":
        if mode == "hrstem":
            return 0.2 * science_map
        if mode == "spectrum":
            scout_map = np.asarray(sample.scout_map, dtype=float)
            hrstem_map = np.asarray(sample.mode_maps["hrstem"], dtype=float)
            spectrum_map = np.asarray(sample.mode_maps["spectrum"], dtype=float)
            contrast_ratio = np.abs(spectrum_map - hrstem_map) / (0.05 + spectrum_map + hrstem_map)
            dark_spectrum = (1.0 - scout_map) * spectrum_map
            return science_map + contrast_ratio + 2.0 * dark_spectrum
        return science_map
    raise ValueError(f"unsupported reward_source: {reward_source}")


def _target_spec(
    sample: ReplaySample,
    reward_source: str,
    target_quantile: float,
) -> dict[str, object]:
    reward_maps = {
        mode: _mode_reward_map(sample, reward_source=reward_source, mode=mode)
        for mode in sample.mode_maps
    }
    pooled_values = np.concatenate([values.reshape(-1) for values in reward_maps.values()])
    threshold = float(np.quantile(pooled_values, target_quantile))
    top_mask = pooled_values >= threshold
    return {
        "reward_maps": reward_maps,
        "threshold": threshold,
        "top_action_count": int(np.count_nonzero(top_mask)),
        "top_action_utility": float(pooled_values[top_mask].sum()),
    }


def benchmark_replay_samples(
    samples: Sequence[ReplaySample],
    budget: float,
    controllers: Sequence[str],
    seed_offset: int = 50_000,
    reward_source: str = "observed",
    target_quantile: float = 0.95,
) -> dict:
    metrics: dict[str, dict[str, list[float]]] = {
        controller: {
            "reward": [],
            "reward_per_cost": [],
            "hotspot_hits": [],
            "aligned_target_hits": [],
            "aligned_target_mass_capture": [],
            "budget_used": [],
        }
        for controller in controllers
    }
    runs = []

    for sample_idx, sample in enumerate(samples):
        target_spec = _target_spec(sample, reward_source=reward_source, target_quantile=target_quantile)
        reward_maps = target_spec["reward_maps"]
        threshold = float(target_spec["threshold"])
        top_action_utility = float(target_spec["top_action_utility"])
        for controller in controllers:
            env = DenseReplayEnv(sample)
            result = run_controller(
                controller,
                env=env,
                budget=budget,
                seed=seed_offset + sample_idx,
            )
            if reward_source == "observed":
                scored_reward = result.total_reward
            else:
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
            metrics[controller]["reward"].append(scored_reward)
            metrics[controller]["reward_per_cost"].append(
                0.0 if result.budget_used == 0 else scored_reward / result.budget_used
            )
            metrics[controller]["hotspot_hits"].append(float(result.hotspot_hits))
            metrics[controller]["aligned_target_hits"].append(float(aligned_target_hits))
            metrics[controller]["aligned_target_mass_capture"].append(
                0.0 if top_action_utility == 0.0 else aligned_target_utility / top_action_utility
            )
            metrics[controller]["budget_used"].append(result.budget_used)
            runs.append(
                {
                    "sample_id": sample.sample_id,
                    "split": sample.split,
                    "controller": controller,
                    "reward": scored_reward,
                    "reward_per_cost": (
                        0.0 if result.budget_used == 0 else scored_reward / result.budget_used
                    ),
                    "hotspot_hits": result.hotspot_hits,
                    "aligned_target_hits": aligned_target_hits,
                    "aligned_target_mass_capture": (
                        0.0 if top_action_utility == 0.0 else aligned_target_utility / top_action_utility
                    ),
                    "budget_used": result.budget_used,
                    "target_quantile": target_quantile,
                    "target_threshold": threshold,
                    "top_action_count": int(target_spec["top_action_count"]),
                }
            )

    summary = {
        controller: {
            metric_name: summarize(metric_values)
            for metric_name, metric_values in controller_metrics.items()
        }
        for controller, controller_metrics in metrics.items()
    }
    best_controller = max(summary.items(), key=lambda item: item[1]["reward"]["mean"])[0]
    baseline = "myopic_scalar" if "myopic_scalar" in summary else controllers[0]
    baseline_reward = summary[baseline]["reward"]["mean"]
    best_reward = summary[best_controller]["reward"]["mean"]
    improvement_vs_baseline = (
        0.0 if baseline_reward == 0 else (best_reward - baseline_reward) / baseline_reward * 100.0
    )

    return {
        "num_samples": len(samples),
        "best_controller": best_controller,
        "baseline_controller": baseline,
        "improvement_vs_baseline_percent": improvement_vs_baseline,
        "target_quantile": target_quantile,
        "summary": summary,
        "runs": runs,
    }
