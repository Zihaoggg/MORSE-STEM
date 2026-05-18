from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the tree structure of an HDF5 file.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args()

    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "h5py is required. Install it in the local .h5inspect environment first."
        ) from exc

    def walk(name: str, obj: h5py.Dataset | h5py.Group, depth: int) -> None:
        indent = "  " * depth
        base = name or "/"
        if isinstance(obj, h5py.Dataset):
            print(f"{indent}{base} [dataset] shape={obj.shape} dtype={obj.dtype}")
            return
        print(f"{indent}{base} [group]")
        if depth >= args.max_depth:
            return
        for key, child in obj.items():
            child_name = f"{base.rstrip('/')}/{key}" if base != "/" else f"/{key}"
            walk(child_name, child, depth + 1)

    with h5py.File(args.path, "r") as handle:
        walk("/", handle, 0)


if __name__ == "__main__":
    main()
