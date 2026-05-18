from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .simulator import Observation, SyntheticStemEnv


def _validate_grid(name: str, grid: list[list[float]]) -> tuple[int, int]:
    if not grid or not grid[0]:
        raise ValueError(f"{name} must be a non-empty 2D grid")
    width = len(grid)
    height = len(grid[0])
    for row in grid:
        if len(row) != height:
            raise ValueError(f"{name} must be rectangular")
    return width, height


def _coerce_grid(values: Any) -> list[list[float]]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("grid must be 2D")
    return array.tolist()


@dataclass(frozen=True)
class ReplaySample:
    sample_id: str
    split: str
    scout_map: list[list[float]]
    mode_maps: dict[str, list[list[float]]]
    costs: dict[str, float]
    science_map: list[list[float]]
    metadata: dict[str, Any]

    @property
    def width(self) -> int:
        return len(self.scout_map)

    @property
    def height(self) -> int:
        return len(self.scout_map[0])

    def to_payload(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "size": {"width": self.width, "height": self.height},
            "modes": {
                "scout": {"cost": self.costs["scout"], "values": self.scout_map},
                **{
                    mode: {"cost": self.costs[mode], "values": values}
                    for mode, values in self.mode_maps.items()
                },
            },
            "science_map": self.science_map,
            "metadata": self.metadata,
        }

    def to_npz_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sample_id": np.array(self.sample_id),
            "split": np.array(self.split),
            "scout": np.asarray(self.scout_map, dtype=float),
            "science_map": np.asarray(self.science_map, dtype=float),
            "metadata_json": np.array(json.dumps(self.metadata)),
            "mode_names": np.array(sorted(self.mode_maps.keys())),
        }
        for mode, values in self.mode_maps.items():
            payload[f"mode_{mode}"] = np.asarray(values, dtype=float)
            payload[f"cost_{mode}"] = np.array(float(self.costs[mode]))
        payload["cost_scout"] = np.array(float(self.costs["scout"]))
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ReplaySample":
        modes = payload["modes"]
        scout_map = modes["scout"]["values"]
        width, height = _validate_grid("scout", scout_map)
        mode_maps = {}
        costs = {"scout": float(modes["scout"]["cost"])}
        for mode, block in modes.items():
            values = block["values"]
            if mode != "scout":
                mode_width, mode_height = _validate_grid(mode, values)
                if (mode_width, mode_height) != (width, height):
                    raise ValueError(f"{mode} grid shape does not match scout grid")
                mode_maps[mode] = values
                costs[mode] = float(block["cost"])
        science_map = payload.get("science_map")
        if science_map is None:
            science_map = mode_maps.get("hrstem") or next(iter(mode_maps.values()))
        science_width, science_height = _validate_grid("science_map", science_map)
        if (science_width, science_height) != (width, height):
            raise ValueError("science_map shape does not match scout grid")
        return cls(
            sample_id=str(payload["sample_id"]),
            split=str(payload.get("split", "unspecified")),
            scout_map=scout_map,
            mode_maps=mode_maps,
            costs=costs,
            science_map=science_map,
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def from_npz_file(cls, path: Path) -> "ReplaySample":
        with np.load(path, allow_pickle=False) as data:
            sample_id = str(data["sample_id"].item())
            split = str(data["split"].item())
            scout_map = _coerce_grid(data["scout"])
            science_map = _coerce_grid(data["science_map"])
            mode_names = [str(item) for item in data["mode_names"].tolist()]
            mode_maps = {mode: _coerce_grid(data[f"mode_{mode}"]) for mode in mode_names}
            costs = {"scout": float(data["cost_scout"].item())}
            for mode in mode_names:
                costs[mode] = float(data[f"cost_{mode}"].item())
            metadata = json.loads(str(data["metadata_json"].item()))
        return cls(
            sample_id=sample_id,
            split=split,
            scout_map=scout_map,
            mode_maps=mode_maps,
            costs=costs,
            science_map=science_map,
            metadata=metadata,
        )


class DenseReplayEnv:
    """Offline replay environment backed by pre-acquired dense grids."""

    def __init__(self, sample: ReplaySample) -> None:
        self.sample = sample
        self.sample_id = sample.sample_id
        self.split = sample.split
        self.width = sample.width
        self.height = sample.height
        self.size = sample.width
        self._scouted: set[tuple[int, int]] = set()
        self._measured: set[tuple[int, int, str]] = set()

    def science(self, x: int, y: int) -> float:
        return self.sample.science_map[x][y]

    def scout(self, x: int, y: int) -> Observation:
        self._scouted.add((x, y))
        return Observation(
            x=x,
            y=y,
            mode="scout",
            value=float(self.sample.scout_map[x][y]),
            cost=float(self.sample.costs["scout"]),
            science_value=self.science(x, y),
        )

    def measure(self, x: int, y: int, mode: str) -> Observation:
        if mode not in self.sample.mode_maps:
            raise ValueError(f"mode {mode} not found in replay sample {self.sample_id}")
        self._measured.add((x, y, mode))
        return Observation(
            x=x,
            y=y,
            mode=mode,
            value=float(self.sample.mode_maps[mode][x][y]),
            cost=float(self.sample.costs[mode]),
            science_value=self.science(x, y),
        )

    def all_points(self) -> list[tuple[int, int]]:
        return [(x, y) for x in range(self.width) for y in range(self.height)]


def load_replay_samples(path: Path, split: str | None = None) -> list[ReplaySample]:
    files: list[Path]
    if path.is_dir():
        files = sorted(
            file
            for file in path.iterdir()
            if file.suffix in {".json", ".npz"} and file.name != "dataset_manifest.json"
        )
    else:
        files = [path]

    samples = []
    for file in files:
        if file.suffix == ".json":
            payload = json.loads(file.read_text(encoding="utf-8"))
            sample = ReplaySample.from_payload(payload)
        elif file.suffix == ".npz":
            sample = ReplaySample.from_npz_file(file)
        else:
            continue
        if split is None or split == "all" or sample.split == split:
            samples.append(sample)
    return samples


def write_replay_sample(path: Path, sample: ReplaySample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(sample.to_payload(), indent=2), encoding="utf-8")
        return
    if path.suffix == ".npz":
        np.savez_compressed(path, **sample.to_npz_payload())
        return
    raise ValueError(f"unsupported replay sample format: {path.suffix}")


def build_synthetic_replay_sample(sample_id: str, split: str, size: int, seed: int) -> ReplaySample:
    env = SyntheticStemEnv(size=size, seed=seed)
    scout_map = []
    hrstem_map = []
    spectrum_map = []
    for x in range(size):
        scout_row = []
        hrstem_row = []
        spectrum_row = []
        for y in range(size):
            scout_row.append(env.scout(x, y).value)
            hrstem_row.append(env.measure(x, y, "hrstem").value)
            spectrum_row.append(env.measure(x, y, "spectrum").value)
        scout_map.append(scout_row)
        hrstem_map.append(hrstem_row)
        spectrum_map.append(spectrum_row)
    return ReplaySample(
        sample_id=sample_id,
        split=split,
        scout_map=scout_map,
        mode_maps={"hrstem": hrstem_map, "spectrum": spectrum_map},
        costs={"scout": 1.0, "hrstem": 4.0, "spectrum": 5.0},
        science_map=env.science_map,
        metadata={
            "source": "synthetic",
            "seed": seed,
            "material_family": "train-material" if split == "train" else "holdout-material",
        },
    )
