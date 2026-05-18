from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import mean

from .simulator import Observation, SyntheticStemEnv


@dataclass
class EpisodeResult:
    controller: str
    total_reward: float
    budget_used: float
    scout_count: int
    hrstem_count: int
    spectrum_count: int
    hotspot_hits: int
    observations: list[Observation]


def _grid_width(env: object) -> int:
    return int(getattr(env, "width", getattr(env, "size")))


def _grid_height(env: object) -> int:
    return int(getattr(env, "height", getattr(env, "size")))


def _distance(x1: int, y1: int, x2: int, y2: int) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _estimate_surface(
    env: SyntheticStemEnv,
    observations: list[Observation],
    calibration_error: float = 0.0,
) -> tuple[list[list[float]], list[list[float]]]:
    width = _grid_width(env)
    height = _grid_height(env)
    estimate: list[list[float]] = []
    uncertainty: list[list[float]] = []
    measured_lookup = {(obs.x, obs.y): obs.value for obs in observations if obs.mode != "scout"}

    for x in range(width):
        est_row: list[float] = []
        unc_row: list[float] = []
        for y in range(height):
            if (x, y) in measured_lookup:
                est_row.append(measured_lookup[(x, y)])
                unc_row.append(0.04)
                continue

            weight_sum = 0.0
            value_sum = 0.0
            nearest_distance = float("inf")
            for obs in observations:
                dist = _distance(x, y, obs.x, obs.y)
                nearest_distance = min(nearest_distance, dist)
                if obs.mode == "scout":
                    transformed_value = max(0.0, min(1.2, obs.value * 1.18))
                    weight = 1.0 / (1.0 + dist * dist)
                else:
                    transformed_value = obs.value
                    weight = 2.6 / (1.0 + dist * dist)
                value_sum += weight * transformed_value
                weight_sum += weight

            if weight_sum == 0.0:
                est = 0.25
                unc = 0.95
            else:
                est = value_sum / weight_sum
                unc = min(1.0, 0.12 + (1.0 / math.sqrt(weight_sum + 1e-6)) + 0.05 * nearest_distance)
                unc += calibration_error
            est_row.append(max(0.0, min(1.3, est)))
            unc_row.append(max(0.04, min(1.2, unc)))
        estimate.append(est_row)
        uncertainty.append(unc_row)
    return estimate, uncertainty


def _calibration_error(observations: list[Observation]) -> float:
    residuals = []
    scout_lookup = {(obs.x, obs.y): obs.value for obs in observations if obs.mode == "scout"}
    for obs in observations:
        if obs.mode == "scout":
            continue
        if (obs.x, obs.y) in scout_lookup:
            predicted = scout_lookup[(obs.x, obs.y)] * 1.18
            residuals.append(abs(predicted - obs.value))
    if not residuals:
        return 0.0
    return min(0.35, mean(residuals))


def _diverse_grid_points(env: SyntheticStemEnv, step: int) -> list[tuple[int, int]]:
    width = _grid_width(env)
    height = _grid_height(env)
    points = []
    offset = max(0, step // 2 - 1)
    for x in range(offset, width, step):
        for y in range(offset, height, step):
            points.append((min(x, width - 1), min(y, height - 1)))
    return points


def _run_raster_budgeted(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    del seed
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0
    for x, y in env.all_points():
        if used + 4.0 > budget:
            break
        obs = env.measure(x, y, "hrstem")
        observations.append(obs)
        used += obs.cost
        reward += obs.value
        hotspot_hits += int(obs.science_value > 0.72)
    return EpisodeResult(
        controller="raster_budgeted",
        total_reward=reward,
        budget_used=used,
        scout_count=0,
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=0,
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def _run_random(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    rng = random.Random(seed)
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0
    points = env.all_points()
    while used + 4.0 <= budget:
        measured_coords = {(obs.x, obs.y) for obs in observations if obs.mode != "scout"}
        scouted_coords = {(obs.x, obs.y) for obs in observations if obs.mode == "scout"}
        measure_candidates = [point for point in points if point not in measured_coords] or points
        scout_candidates = [point for point in points if point not in scouted_coords] or points
        if rng.random() < 0.55 and used + 1.0 <= budget:
            x, y = rng.choice(scout_candidates)
            obs = env.scout(x, y)
        elif used + 6.0 <= budget and rng.random() < 0.4:
            x, y = rng.choice(measure_candidates)
            obs = env.measure(x, y, "spectrum")
        else:
            x, y = rng.choice(measure_candidates)
            obs = env.measure(x, y, "hrstem")
        observations.append(obs)
        used += obs.cost
        if obs.mode != "scout":
            reward += obs.value
            hotspot_hits += int(obs.science_value > 0.72)
    return EpisodeResult(
        controller="random",
        total_reward=reward,
        budget_used=used,
        scout_count=sum(obs.mode == "scout" for obs in observations),
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=sum(obs.mode == "spectrum" for obs in observations),
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def _run_myopic_scalar(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    rng = random.Random(seed)
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0
    warmup_points = _diverse_grid_points(env, step=max(4, max(_grid_width(env), _grid_height(env)) // 6))
    for x, y in warmup_points:
        if used + 1.0 > budget:
            break
        obs = env.scout(x, y)
        observations.append(obs)
        used += obs.cost

    while used + 4.0 <= budget:
        estimate, _ = _estimate_surface(env, observations)
        measured_coords = {(obs.x, obs.y) for obs in observations if obs.mode != "scout"}
        best_point = None
        best_score = -1.0
        for x, y in env.all_points():
            if (x, y) in measured_coords:
                continue
            score = estimate[x][y]
            if score > best_score:
                best_score = score
                best_point = (x, y)
        if best_point is None:
            x, y = rng.choice(env.all_points())
        else:
            x, y = best_point
        obs = env.measure(x, y, "hrstem")
        observations.append(obs)
        used += obs.cost
        reward += obs.value
        hotspot_hits += int(obs.science_value > 0.72)
    return EpisodeResult(
        controller="myopic_scalar",
        total_reward=reward,
        budget_used=used,
        scout_count=sum(obs.mode == "scout" for obs in observations),
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=0,
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def _run_safe_conformal(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    rng = random.Random(seed)
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0

    for x, y in _diverse_grid_points(env, step=max(5, max(_grid_width(env), _grid_height(env)) // 5)):
        if used + 1.0 > budget:
            break
        obs = env.scout(x, y)
        observations.append(obs)
        used += obs.cost

    while used + 4.0 <= budget:
        error = _calibration_error(observations)
        estimate, uncertainty = _estimate_surface(env, observations, calibration_error=error)
        measured_coords = {(obs.x, obs.y) for obs in observations if obs.mode != "scout"}
        scouted_coords = {(obs.x, obs.y) for obs in observations if obs.mode == "scout"}
        best_point = None
        best_score = -1.0
        for x, y in env.all_points():
            if (x, y) in measured_coords:
                continue
            score = estimate[x][y] + 0.5 * uncertainty[x][y]
            if score > best_score:
                best_score = score
                best_point = (x, y)
        if best_point is None:
            x, y = rng.choice(env.all_points())
        else:
            x, y = best_point

        if error > 0.26 and (x, y) not in scouted_coords and used + 1.0 <= budget and uncertainty[x][y] > 0.42:
            obs = env.scout(x, y)
        else:
            obs = env.measure(x, y, "hrstem")
            reward += obs.value
            hotspot_hits += int(obs.science_value > 0.72)
        observations.append(obs)
        used += obs.cost
    return EpisodeResult(
        controller="safe_conformal",
        total_reward=reward,
        budget_used=used,
        scout_count=sum(obs.mode == "scout" for obs in observations),
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=0,
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def _run_greedy_multimodal(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    del seed
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0
    max_dim = max(_grid_width(env), _grid_height(env))

    warmup_points = _diverse_grid_points(env, step=max(6, max_dim // 5))
    for x, y in warmup_points:
        if used + 1.0 > budget:
            break
        obs = env.scout(x, y)
        observations.append(obs)
        used += obs.cost

    scout_target = len(observations) + min(10, max(3, max_dim // 48))
    while used + 4.0 <= budget:
        error = _calibration_error(observations)
        estimate, uncertainty = _estimate_surface(env, observations, calibration_error=0.25 * error)
        scout_count = sum(obs.mode == "scout" for obs in observations)
        measured_coords = {(obs.x, obs.y) for obs in observations if obs.mode != "scout"}
        scout_lookup = {(obs.x, obs.y): obs.value for obs in observations if obs.mode == "scout"}
        scouted_coords = set(scout_lookup)

        best_scout = None
        best_scout_score = -1.0
        for x, y in env.all_points():
            if (x, y) in scouted_coords:
                continue
            diversity_bonus = 0.0
            if observations:
                min_dist = min(_distance(x, y, obs.x, obs.y) for obs in observations)
                diversity_bonus = min(0.20, 0.035 * min_dist)
            score = 0.15 * estimate[x][y] + 1.05 * uncertainty[x][y] + 0.35 * error + diversity_bonus
            if score > best_scout_score:
                best_scout_score = score
                best_scout = (x, y)

        if best_scout is not None and scout_count < scout_target and used + 1.0 <= budget:
            x, y = best_scout
            obs = env.scout(x, y)
            observations.append(obs)
            used += obs.cost
            continue

        best_measure_point = None
        best_measure_score = -1.0
        for x, y in env.all_points():
            if (x, y) in measured_coords:
                continue
            scout_proxy = scout_lookup.get((x, y), max(0.0, min(1.0, estimate[x][y] / 1.1)))
            darkness = 1.0 - scout_proxy
            score = estimate[x][y] + 0.18 * uncertainty[x][y] + 1.45 * darkness * max(estimate[x][y], 0.40)
            if score > best_measure_score:
                best_measure_score = score
                best_measure_point = (x, y)

        if best_measure_point is None:
            break

        x, y = best_measure_point
        scout_proxy = scout_lookup.get((x, y), max(0.0, min(1.0, estimate[x][y] / 1.1)))
        mode = "spectrum" if scout_proxy < 0.62 and used + 5.0 <= budget else "hrstem"
        if mode == "hrstem" and used + 4.0 > budget:
            break
        obs = env.measure(x, y, mode)
        observations.append(obs)
        used += obs.cost
        reward += obs.value
        hotspot_hits += int(obs.science_value > 0.72)

    return EpisodeResult(
        controller="greedy_multimodal",
        total_reward=reward,
        budget_used=used,
        scout_count=sum(obs.mode == "scout" for obs in observations),
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=sum(obs.mode == "spectrum" for obs in observations),
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def _run_budgeted_hierarchical(env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    rng = random.Random(seed)
    observations: list[Observation] = []
    reward = 0.0
    used = 0.0
    hotspot_hits = 0
    max_dim = max(_grid_width(env), _grid_height(env))

    warmup_points = _diverse_grid_points(env, step=max(6, max_dim // 5))
    for x, y in warmup_points:
        if used + 1.0 > budget:
            break
        obs = env.scout(x, y)
        observations.append(obs)
        used += obs.cost

    # Real replay runs showed the previous width-based target could spend most of the
    # budget on repeated scouting. Keep the warmup broad, then allow only a small
    # number of uncertainty-driven follow-up scouts.
    scout_target = len(observations) + min(6, max(2, max_dim // 64))
    while used + 4.0 <= budget:
        error = _calibration_error(observations)
        estimate, uncertainty = _estimate_surface(env, observations, calibration_error=0.35 * error)
        scout_count = sum(obs.mode == "scout" for obs in observations)
        measured_coords = {(obs.x, obs.y) for obs in observations if obs.mode != "scout"}
        scouted_coords = {(obs.x, obs.y) for obs in observations if obs.mode == "scout"}

        best_scout = None
        best_scout_score = -1.0
        for x, y in env.all_points():
            if (x, y) in scouted_coords:
                continue
            diversity_bonus = 0.0
            if observations:
                min_dist = min(_distance(x, y, obs.x, obs.y) for obs in observations)
                diversity_bonus = min(0.25, 0.04 * min_dist)
            score = 0.20 * estimate[x][y] + 0.95 * uncertainty[x][y] + diversity_bonus + 0.40 * error
            if score > best_scout_score:
                best_scout_score = score
                best_scout = (x, y)

        if best_scout is not None and used + 1.0 <= budget and scout_count < scout_target:
            x, y = best_scout
            obs = env.scout(x, y)
        else:
            best_measure_point = None
            best_measure_score = -1.0
            for x, y in env.all_points():
                if (x, y) in measured_coords:
                    continue
                score = estimate[x][y] + 0.25 * uncertainty[x][y]
                if score > best_measure_score:
                    best_measure_score = score
                    best_measure_point = (x, y)
            if best_measure_point is None:
                x, y = rng.choice(env.all_points())
                obs = env.scout(x, y)
            else:
                x, y = best_measure_point
                if (
                    error > 0.24
                    and scout_count < scout_target
                    and (x, y) not in scouted_coords
                    and uncertainty[x][y] > 0.4
                    and used + 5.0 < budget
                ):
                    obs = env.scout(x, y)
                    observations.append(obs)
                    used += obs.cost
                    continue
                mode = "spectrum" if estimate[x][y] > 0.72 and used + 5.0 <= budget else "hrstem"
                if mode == "hrstem" and used + 4.0 > budget:
                    break
                obs = env.measure(x, y, mode)
                reward += obs.value
                hotspot_hits += int(obs.science_value > 0.72)
        observations.append(obs)
        used += obs.cost
    return EpisodeResult(
        controller="budgeted_hierarchical",
        total_reward=reward,
        budget_used=used,
        scout_count=sum(obs.mode == "scout" for obs in observations),
        hrstem_count=sum(obs.mode == "hrstem" for obs in observations),
        spectrum_count=sum(obs.mode == "spectrum" for obs in observations),
        hotspot_hits=hotspot_hits,
        observations=observations,
    )


def run_controller(name: str, env: SyntheticStemEnv, budget: float, seed: int) -> EpisodeResult:
    if name == "raster_budgeted":
        return _run_raster_budgeted(env, budget, seed)
    if name == "random":
        return _run_random(env, budget, seed)
    if name == "myopic_scalar":
        return _run_myopic_scalar(env, budget, seed)
    if name == "safe_conformal":
        return _run_safe_conformal(env, budget, seed)
    if name == "budgeted_hierarchical":
        return _run_budgeted_hierarchical(env, budget, seed)
    if name == "greedy_multimodal":
        return _run_greedy_multimodal(env, budget, seed)
    raise ValueError(f"unknown controller: {name}")
