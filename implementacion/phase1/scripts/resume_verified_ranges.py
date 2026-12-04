#!/usr/bin/env python3
"""Resume an existing prefix with verified HTTP ranges and an expected MD5."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _download_range(url: str, start: int, end: int, output: Path) -> Path:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=120) as response, output.open("wb") as handle:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
            raise ValueError(f"server did not honor range {start}-{end}: {content_range!r}")
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    expected = end - start + 1
    if output.stat().st_size != expected:
        raise ValueError(f"partial range has {output.stat().st_size} bytes, expected {expected}")
    print(f"verified range {start}-{end}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--total-bytes", type=int, required=True)
    parser.add_argument("--md5", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    existing = args.destination.stat().st_size if args.destination.exists() else 0
    if existing >= args.total_bytes:
        raise ValueError("destination is already complete or larger than the remote file")
    remaining = args.total_bytes - existing
    chunk_size = (remaining + args.workers - 1) // args.workers
    ranges = [
        (start, min(start + chunk_size - 1, args.total_bytes - 1))
        for start in range(existing, args.total_bytes, chunk_size)
    ]
    parts = [
        args.destination.with_suffix(f"{args.destination.suffix}.part{index:02d}")
        for index in range(len(ranges))
    ]
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_download_range, args.url, start, end, part)
                for (start, end), part in zip(ranges, parts, strict=True)
            ]
            for future in futures:
                future.result()
        with args.destination.open("ab") as destination:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=1 << 20)
        if args.destination.stat().st_size != args.total_bytes:
            raise ValueError("combined file size mismatch")
        if _md5(args.destination) != args.md5:
            raise ValueError("combined file MD5 mismatch")
    except Exception:
        if args.destination.exists() and args.destination.stat().st_size > existing:
            with args.destination.open("r+b") as destination:
                destination.truncate(existing)
        raise
    finally:
        for part in parts:
            part.unlink(missing_ok=True)
    print(f"verified complete {args.destination} md5={args.md5}")


if __name__ == "__main__":
    main()
