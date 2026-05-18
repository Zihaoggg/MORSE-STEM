from __future__ import annotations

import argparse
import array
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float64)
    return (values - min_value) / (max_value - min_value)


def coerce_dm4_string(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, array.array) and value.typecode == "H":
        try:
            return value.tobytes().decode("utf-16")
        except UnicodeDecodeError:
            return str(value)
    return str(value)


def load_dm4_file_object(fileobj: io.BufferedIOBase, source_name: str) -> tuple[np.ndarray, dict[str, object]]:
    try:
        from dm4 import DM4File
    except ImportError as exc:
        raise SystemExit(
            "dm4 package is required. Use the local .dm4inspect environment."
        ) from exc

    dm4file = DM4File(fileobj)
    root = dm4file.read_directory()
    image_list = root.named_subdirs.get("ImageList")
    if image_list is None or not image_list.unnamed_subdirs:
        raise SystemExit(f"No ImageList entries found in {source_name}")

    candidates: list[tuple[int, dict[str, object], np.ndarray]] = []
    for index, image_dir in enumerate(image_list.unnamed_subdirs):
        if "ImageData" not in image_dir.named_subdirs:
            continue
        image_data = image_dir.named_subdirs["ImageData"]
        if "Data" not in image_data.named_tags or "Dimensions" not in image_data.named_subdirs:
            continue

        dims_dir = image_data.named_subdirs["Dimensions"]
        dims = [int(dm4file.read_tag_data(tag)) for tag in dims_dir.unnamed_tags]
        if len(dims) != 2:
            continue

        raw = np.asarray(dm4file.read_tag_data(image_data.named_tags["Data"]), dtype=np.float64)
        if raw.size != dims[0] * dims[1]:
            continue

        name = None
        if "Name" in image_dir.named_tags:
            name = coerce_dm4_string(dm4file.read_tag_data(image_dir.named_tags["Name"]))
        data_type = None
        pixel_depth = None
        if "DataType" in image_data.named_tags:
            data_type = int(dm4file.read_tag_data(image_data.named_tags["DataType"]))
        if "PixelDepth" in image_data.named_tags:
            pixel_depth = int(dm4file.read_tag_data(image_data.named_tags["PixelDepth"]))

        array = raw.reshape(dims[1], dims[0])
        meta = {
            "candidate_index": index,
            "name": name,
            "width": dims[0],
            "height": dims[1],
            "data_type": data_type,
            "pixel_depth": pixel_depth,
        }
        candidates.append((dims[0] * dims[1], meta, array))

    if not candidates:
        raise SystemExit(f"No readable image candidates found in {source_name}")

    _, chosen_meta, chosen_array = max(candidates, key=lambda item: item[0])
    payload_meta = {
        "source_name": source_name,
        "selected_image": chosen_meta,
        "num_image_candidates": len(candidates),
        "all_candidates": [meta for _, meta, _ in candidates],
    }
    return normalize_map(chosen_array), payload_meta


class _DM4Context:
    def __init__(self, fileobj: io.BufferedIOBase) -> None:
        self.fileobj = fileobj

    def __enter__(self) -> io.BufferedIOBase:
        return self.fileobj

    def __exit__(self, exc_type, exc, tb) -> None:
        self.fileobj.close()


def iter_dm4_sources(input_path: Path) -> list[tuple[str, _DM4Context]]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with ZipFile(input_path) as archive:
            members = sorted(
                info.filename
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".dm4")
            )
            payloads = [
                (Path(member).name, _DM4Context(io.BytesIO(archive.read(member))))
                for member in members
            ]
        return payloads

    if input_path.is_dir():
        files = sorted(file for file in input_path.iterdir() if file.suffix.lower() == ".dm4")
        return [(file.name, _DM4Context(open(file, "rb"))) for file in files]

    if input_path.is_file() and input_path.suffix.lower() == ".dm4":
        return [(input_path.name, _DM4Context(open(input_path, "rb")))]

    raise SystemExit(f"Unsupported input path: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one or more DM4 images into normalized NPZ scout arrays.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for source_name, context in iter_dm4_sources(args.input):
        with context as fileobj:
            image, metadata = load_dm4_file_object(fileobj, source_name=source_name)

        output_path = args.output_dir / f"{Path(source_name).stem}.npz"
        np.savez_compressed(
            output_path,
            image=image,
            metadata_json=np.array(json.dumps(metadata)),
        )
        manifest.append(
            {
                "source_name": source_name,
                "output_file": output_path.name,
                "image_shape": list(image.shape),
                "selected_image": metadata["selected_image"],
            }
        )
        print(f"Wrote {output_path}")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"files": manifest}, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
