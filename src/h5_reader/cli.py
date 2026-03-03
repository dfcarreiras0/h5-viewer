from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def _walk_hdf5(name: str, obj: h5py.HLObject) -> None:
    if isinstance(obj, h5py.Group):
        print(f"[GROUP]   /{name}" if name else "[GROUP]   /")
    elif isinstance(obj, h5py.Dataset):
        shape = tuple(obj.shape)
        print(f"[DATASET] /{name} shape={shape} dtype={obj.dtype}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect an HDF5 file and print groups/datasets metadata."
    )
    parser.add_argument("file", type=Path, help="Path to the HDF5 file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    file_path = args.file

    if not file_path.exists():
        print(f"Error: file does not exist: {file_path}")
        return 1

    try:
        with h5py.File(file_path, "r") as h5_file:
            print(f"File: {file_path}")
            _walk_hdf5("", h5_file)
            h5_file.visititems(_walk_hdf5)
    except OSError:
        # Retry with SWMR mode for files currently being written
        try:
            with h5py.File(file_path, "r", libver="latest", swmr=True) as h5_file:
                print(f"File: {file_path} (SWMR mode)")
                _walk_hdf5("", h5_file)
                h5_file.visititems(_walk_hdf5)
        except OSError as exc:
            print(f"Error: cannot open HDF5 file: {exc}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
