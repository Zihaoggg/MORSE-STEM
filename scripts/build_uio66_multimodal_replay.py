from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stem_autoexp.replay import write_replay_sample

from attach_external_scout_to_replay import (
    attach_scout,
    build_scout_index,
    choose_scout_path,
    extract_scan_key,
)
from convert_stempy_sparse_hdf5_to_replay import convert_sparse_hdf5_to_replay_sample


@dataclass(frozen=True)
class SparseInputSpec:
    source_name: str
    path: Path | None = None
    archive_path: Path | None = None
    archive_member: str | None = None


def derive_sample_id(spec: SparseInputSpec) -> str:
    scan_key = extract_scan_key(spec.source_name)
    if scan_key is not None:
        return scan_key
    return Path(spec.source_name).stem


def iter_sparse_inputs(path: Path) -> list[SparseInputSpec]:
    if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}:
        return [SparseInputSpec(source_name=path.name, path=path)]

    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = sorted(
                info.filename
                for info in archive.infolist()
                if not info.is_dir() and Path(info.filename).suffix.lower() in {".h5", ".hdf5"}
            )
        if not members:
            raise SystemExit(f"No sparse HDF5 files found in archive {path}")
        return [
            SparseInputSpec(
                source_name=Path(member).name,
                archive_path=path,
                archive_member=member,
            )
            for member in members
        ]

    if path.is_dir():
        files = sorted(
            file for file in path.iterdir() if file.suffix.lower() in {".h5", ".hdf5"}
        )
        if not files:
            raise SystemExit(f"No sparse HDF5 files found in {path}")
        return [SparseInputSpec(source_name=file.name, path=file) for file in files]

    raise SystemExit(f"Unsupported sparse input path: {path}")


def filter_sparse_inputs(
    specs: list[SparseInputSpec],
    member_pattern: str | None,
    max_files: int | None,
) -> list[SparseInputSpec]:
    filtered = specs
    if member_pattern is not None:
        lowered = member_pattern.lower()
        filtered = [
            spec
            for spec in filtered
            if lowered in spec.source_name.lower()
            or (spec.archive_member is not None and lowered in spec.archive_member.lower())
        ]
    if max_files is not None:
        filtered = filtered[:max_files]
    if not filtered:
        raise SystemExit("No sparse HDF5 inputs remain after applying filters.")
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build replay samples from sparse UiO-66-style HDF5 scans and optional external scouts."
    )
    parser.add_argument("--sparse-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scout-dir", type=Path, default=None)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--member-pattern", default=None)
    parser.add_argument("--max-files", type=int, default=None)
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
    parser.add_argument("--scout-cost", type=float, default=None)
    scout_mode = parser.add_mutually_exclusive_group()
    scout_mode.add_argument("--strict-scout-match", action="store_true")
    scout_mode.add_argument("--skip-missing-scout", action="store_true")
    args = parser.parse_args()

    sparse_inputs = filter_sparse_inputs(
        iter_sparse_inputs(args.sparse_input),
        member_pattern=args.member_pattern,
        max_files=args.max_files,
    )
    if args.sample_id is not None and len(sparse_inputs) != 1:
        raise SystemExit("--sample-id can only be used when --sparse-input points to a single file.")

    scout_index = build_scout_index(args.scout_dir) if args.scout_dir is not None else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    attached = 0
    missing_scout: list[str] = []
    skipped_missing_scout: list[str] = []

    for spec in sparse_inputs:
        if spec.path is not None:
            input_source: Any = spec.path
        else:
            assert spec.archive_path is not None and spec.archive_member is not None
            with ZipFile(spec.archive_path) as archive:
                input_source = io.BytesIO(archive.read(spec.archive_member))

        sample = convert_sparse_hdf5_to_replay_sample(
            input_path=input_source,
            sample_id=args.sample_id if len(sparse_inputs) == 1 and args.sample_id is not None else derive_sample_id(spec),
            source_name=spec.source_name,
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

        scout_file = None
        if scout_index is not None:
            scout_path = choose_scout_path(sample, scout_index)
            if scout_path is None:
                if args.strict_scout_match:
                    raise SystemExit(f"No scout match found for sample {sample.sample_id}")
                missing_scout.append(sample.sample_id)
                if args.skip_missing_scout:
                    skipped_missing_scout.append(sample.sample_id)
                    print(f"Skipping {sample.sample_id}: no scout match found")
                    continue
            else:
                sample = attach_scout(sample, scout_path=scout_path, scout_cost=args.scout_cost)
                scout_file = scout_path.name
                attached += 1

        output_path = args.output_dir / f"{sample.sample_id}.npz"
        write_replay_sample(output_path, sample)
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "source_file": spec.source_name,
                "archive_member": spec.archive_member,
                "output_file": output_path.name,
                "scout_file": scout_file,
                "split": sample.split,
                "size": [sample.width, sample.height],
            }
        )
        print(f"Wrote {output_path}")

    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "num_samples": len(manifest),
                "num_attached_scouts": attached,
                "missing_scout": missing_scout,
                "skipped_missing_scout": skipped_missing_scout,
                "files": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote manifest to {manifest_path}")
    if missing_scout:
        print(f"Missing scout for {len(missing_scout)} sample(s): {', '.join(missing_scout)}")
    if skipped_missing_scout:
        print(
            "Skipped "
            f"{len(skipped_missing_scout)} sample(s) without scout matches: "
            f"{', '.join(skipped_missing_scout)}"
        )


if __name__ == "__main__":
    main()
