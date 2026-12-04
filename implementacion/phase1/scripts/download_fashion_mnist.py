#!/usr/bin/env python3
"""Explicitly download official Fashion-MNIST IDX files and create the canonical split."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from neurodev.tasks.fashion_mnist import RAW_FILES, prepare_split_manifest

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
EXPECTED_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(data_dir: Path) -> None:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in RAW_FILES.values():
        destination = raw_dir / filename
        if destination.is_file() and _md5(destination) == EXPECTED_MD5[filename]:
            print(f"verified existing {destination}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        print(f"downloading {filename}")
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", temporary)
        actual = _md5(temporary)
        if actual != EXPECTED_MD5[filename]:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"checksum mismatch for {filename}: {actual}")
        temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260819)
    args = parser.parse_args()
    download(args.data_dir)
    output = args.data_dir / "splits" / f"seed_{args.seed}.json"
    manifest = prepare_split_manifest(args.data_dir, output, seed=args.seed)
    print(f"split manifest: {output}")
    print(f"dataset hash: {manifest.dataset_hash}")
    print(f"split hash: {manifest.split_hash}")


if __name__ == "__main__":
    main()

