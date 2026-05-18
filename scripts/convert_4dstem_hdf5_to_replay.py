from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import ReplaySample, write_replay_sample


def radial_masks(shape: tuple[int, int], bf_radius: float, adf_inner: float, adf_outer: float, haadf_inner: float) -> dict[str, np.ndarray]:
    rows, cols = shape
    yy, xx = np.ogrid[:rows, :cols]
    cy = (rows - 1) / 2.0
    cx = (cols - 1) / 2.0
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return {
        "bf": radius <= bf_radius,
        "adf": (radius >= adf_inner) & (radius < adf_outer),
        "haadf": radius >= haadf_inner,
    }


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def integrate_mode(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    integrated = data[:, :, mask].sum(axis=-1)
    return normalize_map(integrated)


def diffraction_variance_map(data: np.ndarray) -> np.ndarray:
    flattened = data.reshape(data.shape[0], data.shape[1], -1)
    variance = flattened.var(axis=-1)
    return normalize_map(variance)


def diffraction_entropy_map(data: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    flattened = data.reshape(data.shape[0], data.shape[1], -1)
    probs = flattened / np.clip(flattened.sum(axis=-1, keepdims=True), eps, None)
    entropy = -(probs * np.log(np.clip(probs, eps, None))).sum(axis=-1)
    return normalize_map(entropy)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a 4D-STEM HDF5 dataset into replay format using virtual detectors.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset-path", default="/ds")
    parser.add_argument("--sample-id", default="sto_small")
    parser.add_argument("--split", default="test")
    parser.add_argument("--bf-radius", type=float, default=8.0)
    parser.add_argument("--adf-inner", type=float, default=10.0)
    parser.add_argument("--adf-outer", type=float, default=20.0)
    parser.add_argument("--haadf-inner", type=float, default=22.0)
    parser.add_argument(
        "--science-mode",
        choices=["weighted", "variance", "entropy", "adf", "haadf"],
        default="weighted",
    )
    parser.add_argument("--output-format", choices=["json", "npz"], default="npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("h5py is required to convert HDF5 4D-STEM data.") from exc

    with h5py.File(args.input, "r") as handle:
        data = np.asarray(handle[args.dataset_path], dtype=np.float64)

    if data.ndim != 4:
        raise SystemExit(f"Expected a 4D dataset, got shape {data.shape}")

    detector_shape = (data.shape[2], data.shape[3])
    masks = radial_masks(
        shape=detector_shape,
        bf_radius=args.bf_radius,
        adf_inner=args.adf_inner,
        adf_outer=args.adf_outer,
        haadf_inner=args.haadf_inner,
    )
    scout_map = integrate_mode(data, masks["bf"])
    hrstem_map = integrate_mode(data, masks["adf"])
    spectrum_map = integrate_mode(data, masks["haadf"])
    if args.science_mode == "weighted":
        science_map = normalize_map(0.65 * hrstem_map + 0.35 * spectrum_map)
    elif args.science_mode == "variance":
        science_map = diffraction_variance_map(data)
    elif args.science_mode == "entropy":
        science_map = diffraction_entropy_map(data)
    elif args.science_mode == "adf":
        science_map = hrstem_map.copy()
    elif args.science_mode == "haadf":
        science_map = spectrum_map.copy()
    else:
        raise ValueError(f"unsupported science mode: {args.science_mode}")

    sample = ReplaySample(
        sample_id=args.sample_id,
        split=args.split,
        scout_map=scout_map.tolist(),
        mode_maps={
            "hrstem": hrstem_map.tolist(),
            "spectrum": spectrum_map.tolist(),
        },
        costs={"scout": 1.0, "hrstem": 4.0, "spectrum": 5.0},
        science_map=science_map.tolist(),
        metadata={
            "source_file": args.input.name,
            "source_dataset_path": args.dataset_path,
            "conversion": "virtual_detector_integration",
            "science_mode": args.science_mode,
            "detector_shape": detector_shape,
            "virtual_detectors": {
                "bf_radius": args.bf_radius,
                "adf_inner": args.adf_inner,
                "adf_outer": args.adf_outer,
                "haadf_inner": args.haadf_inner,
            },
        },
    )
    write_replay_sample(args.output, sample)
    print(f"Wrote replay sample to {args.output}")


if __name__ == "__main__":
    main()
