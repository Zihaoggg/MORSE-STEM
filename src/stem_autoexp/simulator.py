from __future__ import annotations

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class Observation:
    x: int
    y: int
    mode: str
    value: float
    cost: float
    science_value: float


class SyntheticStemEnv:
    """Toy environment for dose-budgeted STEM acquisition research.

    The environment mimics three facts common in automated STEM:
    1. A cheap scout scan is noisy and can drift across material domains.
    2. High-value regions are sparse.
    3. Expensive modalities reveal more value but rapidly consume dose budget.
    """

    def __init__(self, size: int = 24, hotspots: int = 4, seed: int = 0) -> None:
        self.size = size
        self.width = size
        self.height = size
        self.hotspots = hotspots
        self.seed = seed
        self._rng = random.Random(seed)
        self.science_map = self._build_science_map()
        self.domain_map = self._build_domain_map()
        self._scouted: set[tuple[int, int]] = set()
        self._measured: set[tuple[int, int, str]] = set()

    def _build_science_map(self) -> list[list[float]]:
        centers: list[tuple[float, float, float, float]] = []
        for _ in range(self.hotspots):
            centers.append(
                (
                    self._rng.uniform(0.1, 0.9) * self.size,
                    self._rng.uniform(0.1, 0.9) * self.size,
                    self._rng.uniform(1.8, 4.8),
                    self._rng.uniform(0.7, 1.5),
                )
            )

        grid: list[list[float]] = []
        max_value = 0.0
        for x in range(self.size):
            row: list[float] = []
            for y in range(self.size):
                value = 0.02 + 0.03 * self._rng.random()
                for cx, cy, sigma, amp in centers:
                    dx = x - cx
                    dy = y - cy
                    value += amp * math.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
                row.append(value)
                max_value = max(max_value, value)
            grid.append(row)

        for x in range(self.size):
            for y in range(self.size):
                grid[x][y] /= max_value
        return grid

    def _build_domain_map(self) -> list[list[float]]:
        domain_center_x = self._rng.uniform(0.25, 0.75) * self.size
        domain_center_y = self._rng.uniform(0.25, 0.75) * self.size
        domain_radius = self._rng.uniform(0.18, 0.3) * self.size
        grid: list[list[float]] = []
        for x in range(self.size):
            row: list[float] = []
            for y in range(self.size):
                dx = x - domain_center_x
                dy = y - domain_center_y
                distance = math.sqrt(dx * dx + dy * dy)
                if distance < domain_radius:
                    row.append(1.0)
                elif distance < domain_radius * 1.5:
                    row.append(0.4)
                else:
                    row.append(0.0)
            grid.append(row)
        return grid

    def science(self, x: int, y: int) -> float:
        return self.science_map[x][y]

    def domain(self, x: int, y: int) -> float:
        return self.domain_map[x][y]

    def scout(self, x: int, y: int) -> Observation:
        self._scouted.add((x, y))
        science_value = self.science(x, y)
        domain_shift = self.domain(x, y)
        noise = self._rng.gauss(0.0, 0.12)
        value = 0.65 * science_value + 0.25 * domain_shift + noise
        value = max(0.0, min(1.0, value))
        return Observation(x=x, y=y, mode="scout", value=value, cost=1.0, science_value=science_value)

    def measure(self, x: int, y: int, mode: str) -> Observation:
        if mode == "hrstem":
            cost = 4.0
            noise = self._rng.gauss(0.0, 0.04)
            value = 0.78 * self.science(x, y) + 0.04 * self.domain(x, y) + noise
        elif mode == "spectrum":
            cost = 5.0
            noise = self._rng.gauss(0.0, 0.03)
            hotspot_bonus = 0.45 if self.science(x, y) > 0.72 else 0.0
            value = 1.55 * self.science(x, y) + hotspot_bonus + noise
        else:
            raise ValueError(f"unknown mode: {mode}")
        self._measured.add((x, y, mode))
        value = max(0.0, min(1.4, value))
        return Observation(
            x=x,
            y=y,
            mode=mode,
            value=value,
            cost=cost,
            science_value=self.science(x, y),
        )

    def all_points(self) -> list[tuple[int, int]]:
        return [(x, y) for x in range(self.size) for y in range(self.size)]
