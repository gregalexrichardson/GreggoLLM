#!/usr/bin/env python3
"""Download document samples for a pretraining phase, measured in tokenizer tokens."""

import argparse
import json
import os
from pathlib import Path
import random
import tempfile
from urllib.parse import quote

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "climbmix": "karpathy/climbmix-400b-shuffle",
    "python": "hongliu9903/stack_edu_python",
}
PHASES = {"1K": 1_000, "1M": 1_000_000, "10M": 10_000_000, "100M": 100_000_000, "1B": 1_000_000_000}


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def dataset_info(repo, session):
    response = session.get(f"https://huggingface.co/api/datasets/{repo}", timeout=60)
    response.raise_for_status()
    info = response.json()
    paths = sorted(x["rfilename"] for x in info["siblings"] if x["rfilename"].endswith(".parquet"))
    if not paths:
        raise RuntimeError(f"No Parquet files found in {repo}")
    return {"repo": repo, "revision": info["sha"], "files": paths}


def download_shard(session, source, path, destination):
    url = (f"https://huggingface.co/datasets/{source['repo']}/resolve/"
           f"{source['revision']}/{quote(path, safe='/')}")
    with session.get(url, stream=True, timeout=(30, 120), params={"download": "true"}) as response:
        response.raise_for_status()
        with open(destination, "wb") as out:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    out.write(chunk)


def completed_parts(directory):
    # A final part's filename records its token and document counts. Temporary
    # files are ignored, so interrupted parts are downloaded and processed again.
    total_tokens = total_documents = 0
    indices = set()
    for path in directory.glob("part-*-tokens-*-docs-*.jsonl"):
        fields = path.stem.split("-")
        index, tokens, documents = int(fields[1]), int(fields[3]), int(fields[5])
        indices.add(index)
        total_tokens += tokens
        total_documents += documents
    return indices, total_tokens, total_documents


def process_source(name, source, target, directory, tokenizer, session, seed):
    directory.mkdir(parents=True, exist_ok=True)
    files = list(source["files"])
    random.Random(f"{seed}:{name}").shuffle(files)
    done, total, documents = completed_parts(directory)
    print(f"{name}: {total:,}/{target:,} tokens already saved", flush=True)
    for index, path in enumerate(files):
        if total >= target:
            break
        if index in done:
            continue
        print(f"{name}: downloading shard {index + 1}/{len(files)}: {path}", flush=True)
        # The original compressed Parquet shard is temporary; only selected
        # documents are retained. A large shard can still require substantial disk.
        with tempfile.TemporaryDirectory(prefix="download-", dir=directory) as temp_dir:
            parquet_path = Path(temp_dir) / "source.parquet"
            part_path = Path(temp_dir) / "part.jsonl"
            download_shard(session, source, path, parquet_path)
            part_tokens = part_documents = 0
            parquet = pq.ParquetFile(parquet_path)
            with part_path.open("w", encoding="utf-8") as out:
                for batch in parquet.iter_batches(batch_size=128, columns=["text"]):
                    texts = batch.column(0).to_pylist()
                    valid = [text for text in texts if isinstance(text, str) and text]
                    # Count an EOS token per document, as the training pipeline will.
                    for text, encoded in zip(valid, tokenizer.encode_batch(valid, add_special_tokens=False)):
                        count = len(encoded.ids) + 1
                        out.write(json.dumps({"text": text, "source": name, "shard": path}, ensure_ascii=False) + "\n")
                        part_tokens += count
                        part_documents += 1
                        if total + part_tokens >= target:
                            break
                    if total + part_tokens >= target:
                        break
            if part_documents:
                final = directory / f"part-{index:06d}-tokens-{part_tokens}-docs-{part_documents}.jsonl"
                os.replace(part_path, final)
                total += part_tokens
                documents += part_documents
                print(f"{name}: saved {total:,}/{target:,} tokens in {documents:,} documents", flush=True)
    if total < target:
        raise RuntimeError(f"{name} exhausted: only {total:,} of {target:,} tokens available")
    return {"tokens_including_eos": total, "documents": documents}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES, help="approximate total token budget across both datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Data" / "downloads", help="parent directory for phase outputs")
    parser.add_argument("--seed", type=int, default=42, help="seed for repeatable shard order (default: 42)")
    args = parser.parse_args()
    tokenizer_path = ROOT / "Tokenizer" / "tokenizer.json"
    import hashlib
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.token_to_id("<|eos|>") is None:
        parser.error("tokenizer is missing <|eos|>")
    output = args.output_dir / args.phase
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    with requests.Session() as session:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["seed"] != args.seed or manifest["tokenizer_sha256"] != tokenizer_hash:
                parser.error("existing phase uses a different seed or tokenizer; choose another output directory")
        else:
            manifest = {"phase": args.phase, "target_tokens": PHASES[args.phase], "seed": args.seed,
                        "tokenizer_sha256": tokenizer_hash,
                        "sources": {name: dataset_info(repo, session) for name, repo in SOURCES.items()}}
            write_json(manifest_path, manifest)
        results = {}
        for name, source in manifest["sources"].items():
            results[name] = process_source(name, source, PHASES[args.phase] // 2,
                                           output / name, tokenizer, session, args.seed)
        manifest["results"] = results
        write_json(manifest_path, manifest)
    print(f"Finished. Documents and manifest: {output}")


if __name__ == "__main__":
    main()
