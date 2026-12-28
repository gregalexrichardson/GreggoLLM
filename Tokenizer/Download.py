#!/usr/bin/env python3
"""Download random text samples from the two tokenizer training datasets."""

import argparse
import os
from pathlib import Path
import random
import tempfile
from urllib.parse import quote

import pyarrow.parquet as pq
import requests

DATASETS = (
    ("karpathy/climbmix-400b-shuffle", "climbmix.txt"),
    ("hongliu9903/stack_edu_python", "stack_edu_python.txt"),
)


def download_sample(repo, output, target_bytes, rng, force):
    response = requests.get(f"https://huggingface.co/api/datasets/{repo}", timeout=60)
    response.raise_for_status()
    metadata = response.json()
    revision = metadata["sha"]
    files = [item["rfilename"] for item in metadata["siblings"] if item["rfilename"].endswith(".parquet")]
    if not files:
        raise RuntimeError(f"No Parquet files found in {repo}")
    files.sort()
    rng.shuffle(files)
    total = 0
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as out:
            temp_path = Path(out.name)
            for path in files:
                print(f"{repo}: downloading {path}", flush=True)
                url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(path, safe='/')}"
                with requests.get(url, stream=True, timeout=120, params={"download": "true"}) as response:
                    response.raise_for_status()
                    with tempfile.TemporaryFile() as shard:
                        for chunk in response.iter_content(1024 * 1024):
                            shard.write(chunk)
                        shard.seek(0)
                        parquet = pq.ParquetFile(shard)
                        groups = list(range(parquet.num_row_groups))
                        rng.shuffle(groups)
                        for group in groups:
                            rows = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
                            rng.shuffle(rows)
                            for row in rows:
                                if isinstance(row, str):
                                    data = row.encode("utf-8") + b"\n\n"
                                    out.write(data)
                                    total += len(data)
                                    if total >= target_bytes:
                                        break
                            if total >= target_bytes:
                                break
                if total >= target_bytes:
                    break
        if total < target_bytes:
            raise RuntimeError(f"{repo} exhausted after {total} bytes")
        if force:
            os.replace(temp_path, output)
        else:
            os.link(temp_path, output)
            temp_path.unlink()
        print(f"Wrote {output}: {total:,} bytes (revision {revision})", flush=True)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=250_000_000, help="minimum output size per dataset (default: 250,000,000)")
    parser.add_argument("--seed", type=int, help="random seed for repeatable shard and row selection")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "Data")
    parser.add_argument("--force", action="store_true", help="replace existing output files")
    args = parser.parse_args()
    if args.bytes <= 0:
        parser.error("--bytes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = [str(args.output_dir / name) for _, name in DATASETS if (args.output_dir / name).exists()]
    if existing and not args.force:
        parser.error(f"output already exists: {', '.join(existing)}; use --force to replace")
    rng = random.Random(args.seed)
    for repo, name in DATASETS:
        download_sample(repo, args.output_dir / name, args.bytes, rng, args.force)


if __name__ == "__main__":
    main()
