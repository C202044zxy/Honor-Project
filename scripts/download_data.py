#!/usr/bin/env python3
"""Download compact public heterogeneous Twitter benchmarks (MGTAB / Cresci-15)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
import urllib.request


DATASETS = {
    "mgtab": {
        "gdrive_id": "1gbWNOoU1JB8RrTu2a5j9KMNVa9wX72Fe",
        "filename": "MGTAB.zip",
        "description": "MGTAB (10,199 labeled users, 7 relation types, metadata + LaBSE embeddings)",
    },
    "cresci15": {
        "gdrive_id": "1AzMUNt70we5G2DShS8hk5qH95VR9HfD3",
        "filename": "Cresci-15.zip",
        "description": "Standardized Cresci-15 (5,301 labeled users, multi-modal embeddings)",
    },
}


def download_dataset(name: str, out_dir: Path) -> None:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")
    spec = DATASETS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / spec["filename"]

    if not zip_path.exists():
        url = (
            f"https://drive.usercontent.google.com/download"
            f"?id={spec['gdrive_id']}&export=download&confirm=t"
        )
        print(f"Downloading {spec['description']} -> {zip_path}")
        urllib.request.urlretrieve(url, zip_path)
    else:
        print(f"Archive already exists: {zip_path}")

    print(f"Extracting {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download compact Twitter graph datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="mgtab",
        choices=list(DATASETS.keys()),
        help="Dataset to download (default: mgtab)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory (default: data/raw)",
    )
    args = parser.parse_args()
    download_dataset(args.dataset, args.out_dir)


if __name__ == "__main__":
    main()
