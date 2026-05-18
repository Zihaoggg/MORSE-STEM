from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stem_autoexp.replay import ReplaySample, write_replay_sample


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def radial_labels(
    shape: tuple[int, int],
    bf_radius: float,
    adf_inner: float,
    adf_outer: float,
    haadf_inner: float,
) -> np.ndarray:
    rows, cols = shape
    yy, xx = np.ogrid[:rows, :cols]
    cy = (rows - 1) / 2.0
    cx = (cols - 1) / 2.0
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    labels = np.zeros((rows, cols), dtype=np.uint8)
    labels[radius <= bf_radius] = 1
    labels[(radius >= adf_inner) & (radius < adf_outer)] = 2
    labels[radius >= haadf_inner] = 3
    return labels.reshape(-1)


def decode_names(values: object) -> list[str]:
    if values is None:
        return []
    names = np.asarray(values)
    if names.ndim == 0:
        names = names.reshape(1)
    result = []
    for item in names.tolist():
        if isinstance(item, bytes):
            result.append(item.decode("utf-8", errors="replace"))
        else:
            result.append(str(item))
    return result


def require_attr_pair(attrs: object, prefix: str) -> tuple[int, int]:
    try:
        width = int(attrs[f"{prefix}x"])
        height = int(attrs[f"{prefix}y"])
    except KeyError as exc:
        raise SystemExit(f"Missing required attribute pair for prefix {prefix!r}.") from exc
    return width, height


def orient_scan_coords(
    coords: np.ndarray,
    scan_shape: tuple[int, int],
    coordinate_order: str,
) -> np.ndarray:
    scan_w, scan_h = scan_shape

    def fits(values: np.ndarray) -> bool:
        return bool(
            np.all(values[:, 0] >= 0)
            and np.all(values[:, 0] < scan_w)
            and np.all(values[:, 1] >= 0)
            and np.all(values[:, 1] < scan_h)
        )

    coords = np.asarray(coords, dtype=np.int64)
    if coordinate_order == "xy":
        oriented = coords
    elif coordinate_order == "yx":
        oriented = coords[:, ::-1]
    else:
        oriented = coords
        swapped = coords[:, ::-1]
        if not fits(oriented) and fits(swapped):
            oriented = swapped

    if not fits(oriented):
        raise SystemExit(
            f"Scan positions do not fit declared scan shape {scan_shape}. "
            f"Use --coordinate-order to override if needed."
        )
    return oriented


def load_scan_positions(
    dataset: object,
    n_frames: int,
    scan_shape: tuple[int, int],
    coordinate_order: str,
) -> np.ndarray:
    raw = np.asarray(dataset)
    if raw.ndim == 2 and raw.shape[1] == 2:
        coords = raw
    elif raw.ndim == 2 and raw.shape[0] == 2:
        coords = raw.T
    elif raw.ndim == 1 and raw.size == n_frames * 2:
        coords = raw.reshape(n_frames, 2)
    elif raw.ndim == 1 and raw.size == n_frames:
        flat = raw.astype(np.int64, copy=False)
        scan_w, scan_h = scan_shape
        if np.any(flat < 0) or np.any(flat >= scan_w * scan_h):
            raise SystemExit("Flattened scan position indices fall outside the scan extent.")
        x_coords, y_coords = np.unravel_index(flat, (scan_w, scan_h))
        coords = np.column_stack([x_coords, y_coords])
    else:
        raise SystemExit(
            f"Unsupported scan_positions layout: shape={raw.shape}, ndim={raw.ndim}."
        )

    return orient_scan_coords(coords, scan_shape=scan_shape, coordinate_order=coordinate_order)


def orient_stem_image(image: np.ndarray, scan_shape: tuple[int, int]) -> np.ndarray:
    scan_w, scan_h = scan_shape
    if image.shape == (scan_w, scan_h):
        return image.astype(np.float64, copy=False)
    if image.shape == (scan_h, scan_w):
        return image.T.astype(np.float64, copy=False)
    if image.size == scan_w * scan_h:
        return image.reshape(scan_w, scan_h).astype(np.float64, copy=False)
    raise SystemExit(
        f"Stem image shape {image.shape} does not match scan shape {scan_shape}."
    )


def load_stem_image(
    handle: object,
    scan_shape: tuple[int, int],
    stem_image_index: int,
    stem_image_name: str | None,
) -> tuple[np.ndarray | None, dict[str, object]]:
    if "stem" not in handle or "images" not in handle["stem"]:
        return None, {"available": False}

    dataset = handle["stem"]["images"]
    names = decode_names(dataset.attrs.get("names"))
    metadata: dict[str, object] = {
        "available": True,
        "dataset_shape": tuple(int(dim) for dim in dataset.shape),
        "names": names,
    }

    if dataset.ndim == 2:
        image = np.asarray(dataset)
        metadata["selected_index"] = 0
        metadata["selected_name"] = names[0] if names else "image_0"
        return normalize_map(orient_stem_image(image, scan_shape)), metadata

    if dataset.ndim != 3:
        raise SystemExit(
            f"Unsupported stem/images layout: shape={dataset.shape}, ndim={dataset.ndim}."
        )

    if stem_image_name is not None:
        lowered = stem_image_name.lower()
        matches = [idx for idx, name in enumerate(names) if name.lower() == lowered]
        if not matches:
            raise SystemExit(
                f"Stem image name {stem_image_name!r} was not found in names={names}."
            )
        selected_index = matches[0]
    else:
        selected_index = stem_image_index

    if selected_index < 0 or selected_index >= dataset.shape[0]:
        raise SystemExit(
            f"Stem image index {selected_index} is out of range for shape {dataset.shape}."
        )

    image = np.asarray(dataset[selected_index])
    metadata["selected_index"] = int(selected_index)
    metadata["selected_name"] = (
        names[selected_index] if selected_index < len(names) else f"image_{selected_index}"
    )
    return normalize_map(orient_stem_image(image, scan_shape)), metadata


def accumulate_sparse_maps(
    frames_dataset: object,
    coords: np.ndarray,
    scan_shape: tuple[int, int],
    detector_labels: np.ndarray,
    progress_every: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    scan_w, scan_h = scan_shape
    totals = np.zeros((scan_w, scan_h), dtype=np.float64)
    bf = np.zeros((scan_w, scan_h), dtype=np.float64)
    adf = np.zeros((scan_w, scan_h), dtype=np.float64)
    haadf = np.zeros((scan_w, scan_h), dtype=np.float64)
    repeats = np.zeros((scan_w, scan_h), dtype=np.int32)

    n_frames = min(len(frames_dataset), coords.shape[0])
    detector_size = detector_labels.shape[0]

    for index in range(n_frames):
        x_coord = int(coords[index, 0])
        y_coord = int(coords[index, 1])
        repeats[x_coord, y_coord] += 1

        events = np.asarray(frames_dataset[index], dtype=np.int64).reshape(-1)
        if events.size == 0:
            continue

        valid = events[(events >= 0) & (events < detector_size)]
        if valid.size == 0:
            continue

        hist = np.bincount(detector_labels[valid], minlength=4)
        totals[x_coord, y_coord] += float(valid.size)
        bf[x_coord, y_coord] += float(hist[1])
        adf[x_coord, y_coord] += float(hist[2])
        haadf[x_coord, y_coord] += float(hist[3])

        if progress_every > 0 and (index + 1) % progress_every == 0:
            print(f"Processed {index + 1}/{n_frames} sparse frames")

    divisor = np.maximum(repeats, 1)
    return {
        "total": totals / divisor,
        "bf": bf / divisor,
        "adf": adf / divisor,
        "haadf": haadf / divisor,
    }, repeats


def build_science_map(science_mode: str, event_maps: dict[str, np.ndarray]) -> np.ndarray:
    if science_mode == "weighted":
        return normalize_map(0.65 * event_maps["adf"] + 0.35 * event_maps["haadf"])
    if science_mode == "adf":
        return normalize_map(event_maps["adf"])
    if science_mode == "haadf":
        return normalize_map(event_maps["haadf"])
    if science_mode == "total":
        return normalize_map(event_maps["total"])
    if science_mode == "haadf_fraction":
        ratio = event_maps["haadf"] / np.clip(event_maps["total"], 1e-12, None)
        return normalize_map(ratio)
    raise ValueError(f"unsupported science mode: {science_mode}")


def convert_sparse_hdf5_to_replay_sample(
    input_path: Any,
    sample_id: str | None = None,
    source_name: str | None = None,
    split: str = "test",
    coordinate_order: str = "auto",
    stem_image_index: int = 0,
    stem_image_name: str | None = None,
    scout_source: str = "stem",
    bf_radius: float = 12.0,
    adf_inner: float = 20.0,
    adf_outer: float = 60.0,
    haadf_inner: float = 80.0,
    science_mode: str = "weighted",
    progress_every: int = 5000,
) -> ReplaySample:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "h5py is required to convert sparse HDF5 data. "
            "Use the local .h5inspect environment if needed."
        ) from exc

    if source_name is not None:
        resolved_source_name = source_name
    elif hasattr(input_path, "name"):
        resolved_source_name = str(getattr(input_path, "name"))
    else:
        resolved_source_name = str(input_path)

    resolved_sample_id = sample_id or Path(resolved_source_name).stem

    with h5py.File(input_path, "r") as handle:
        if "electron_events" not in handle:
            raise SystemExit("Expected group /electron_events in the sparse HDF5 file.")
        electron_events = handle["electron_events"]
        if "frames" not in electron_events or "scan_positions" not in electron_events:
            raise SystemExit(
                "Expected /electron_events/frames and /electron_events/scan_positions."
            )

        frames_dataset = electron_events["frames"]
        scan_positions_dataset = electron_events["scan_positions"]

        detector_shape = require_attr_pair(frames_dataset.attrs, prefix="N")
        scan_shape = require_attr_pair(scan_positions_dataset.attrs, prefix="N")
        coords = load_scan_positions(
            scan_positions_dataset,
            n_frames=len(frames_dataset),
            scan_shape=scan_shape,
            coordinate_order=coordinate_order,
        )
        detector_labels = radial_labels(
            shape=detector_shape,
            bf_radius=bf_radius,
            adf_inner=adf_inner,
            adf_outer=adf_outer,
            haadf_inner=haadf_inner,
        )

        event_maps, repeats = accumulate_sparse_maps(
            frames_dataset=frames_dataset,
            coords=coords,
            scan_shape=scan_shape,
            detector_labels=detector_labels,
            progress_every=progress_every,
        )
        stem_image, stem_metadata = load_stem_image(
            handle=handle,
            scan_shape=scan_shape,
            stem_image_index=stem_image_index,
            stem_image_name=stem_image_name,
        )

    normalized_maps = {name: normalize_map(values) for name, values in event_maps.items()}
    if scout_source == "stem" and stem_image is not None:
        scout_map = stem_image
        resolved_scout_source = "stem_image"
    elif scout_source == "stem":
        scout_map = normalized_maps["bf"]
        resolved_scout_source = "bf_fallback"
    else:
        scout_map = normalized_maps[scout_source]
        resolved_scout_source = scout_source

    return ReplaySample(
        sample_id=resolved_sample_id,
        split=split,
        scout_map=scout_map.tolist(),
        mode_maps={
            "hrstem": normalized_maps["adf"].tolist(),
            "spectrum": normalized_maps["haadf"].tolist(),
        },
        costs={"scout": 1.0, "hrstem": 4.0, "spectrum": 5.0},
        science_map=build_science_map(science_mode, event_maps).tolist(),
        metadata={
            "source_file": Path(resolved_source_name).name,
            "source_name": resolved_source_name,
            "source_format": "stempy_sparse_hdf5",
            "scan_shape": scan_shape,
            "detector_shape": detector_shape,
            "coordinate_order": coordinate_order,
            "conversion": "sparse_event_virtual_detectors",
            "science_mode": science_mode,
            "scout_source": resolved_scout_source,
            "stem_image": stem_metadata,
            "frame_count": int(coords.shape[0]),
            "revisited_positions": int(np.count_nonzero(repeats > 1)),
            "zero_observation_positions": int(np.count_nonzero(repeats == 0)),
            "virtual_detectors": {
                "bf_radius": bf_radius,
                "adf_inner": adf_inner,
                "adf_outer": adf_outer,
                "haadf_inner": haadf_inner,
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a stempy sparse HDF5 file into replay format."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--coordinate-order", choices=["auto", "xy", "yx"], default="auto")
    parser.add_argument("--stem-image-index", type=int, default=0)
    parser.add_argument("--stem-image-name", default=None)
    parser.add_argument(
        "--scout-source",
        choices=["stem", "total", "bf", "adf", "haadf"],
        default="stem",
    )
    parser.add_argument("--bf-radius", type=float, default=12.0)
    parser.add_argument("--adf-inner", type=float, default=20.0)
    parser.add_argument("--adf-outer", type=float, default=60.0)
    parser.add_argument("--haadf-inner", type=float, default=80.0)
    parser.add_argument(
        "--science-mode",
        choices=["weighted", "adf", "haadf", "total", "haadf_fraction"],
        default="weighted",
    )
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--output-format", choices=["json", "npz"], default="npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample = convert_sparse_hdf5_to_replay_sample(
        input_path=args.input,
        sample_id=args.sample_id,
        source_name=args.input.name,
        split=args.split,
        coordinate_order=args.coordinate_order,
        stem_image_index=args.stem_image_index,
        stem_image_name=args.stem_image_name,
        scout_source=args.scout_source,
        bf_radius=args.bf_radius,
        adf_inner=args.adf_inner,
        adf_outer=args.adf_outer,
        haadf_inner=args.haadf_inner,
        science_mode=args.science_mode,
        progress_every=args.progress_every,
    )
    write_replay_sample(args.output, sample)
    print(f"Wrote replay sample to {args.output}")


if __name__ == "__main__":
    main()
