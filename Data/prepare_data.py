#!/usr/bin/env python3
"""Split downloaded documents and prepare binary token streams for training."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from tokenizers import Tokenizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = PROJECT_DIR / "Tokenizer" / "tokenizer.json"


def sha256_of(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def choose_split(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], byteorder="big")
    return "validation" if value % 100 == 0 else "train"


def prepare(phase, download_dir, output_dir, tokenizer_path):
    with (download_dir / "manifest.json").open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    token_sha256 = sha256_of(tokenizer_path)
    if manifest["tokenizer_sha256"] != token_sha256:
        raise ValueError("Tokenizer doesn't match the download manifest.")
    if "results" not in manifest:
        raise ValueError("The download is incomplete. Finish it before preparing data.")
    if manifest["phase"] != phase:
        raise ValueError("Download manifest phase does not match the requested phase.")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("The tokenizer does not have an <|eos|> token.")

    source_parts = {}
    for name in ("climbmix", "python"):
        source_parts[name] = sorted((download_dir / name).glob("part-*.jsonl"))
        if not source_parts[name]:
            raise ValueError(f"No downloaded parts found for {name} in {download_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    counts = {split: {"documents": 0, "tokens": 0} for split in ("train", "validation")}

    # Build in a temporary sibling directory. Only publish after all files succeed.
    with tempfile.TemporaryDirectory(prefix=f".{phase}-", dir=output_dir.parent) as temp:
        temp_dir = Path(temp)
        with (temp_dir / "train.bin").open("wb") as train_file, \
             (temp_dir / "validation.bin").open("wb") as validation_file:
            output_files = {"train": train_file, "validation": validation_file}
            for name, paths in source_parts.items():
                for path in paths:
                    print(f"Preparing {path}", flush=True)
                    with path.open("r", encoding="utf-8") as file:
                        for line in file:
                            text = json.loads(line)["text"]
                            split = choose_split(text)
                            token_ids = tokenizer.encode(text, add_special_tokens=False).ids
                            token_ids.append(eos_id)
                            if min(token_ids) < 0 or max(token_ids) > 65535:
                                raise ValueError("A token ID does not fit in uint16.")
                            np.asarray(token_ids, dtype="<u2").tofile(output_files[split])
                            counts[split]["documents"] += 1
                            counts[split]["tokens"] += len(token_ids)

        metadata = {
            "phase": phase,
            "tokenizer_sha256": token_sha256,
            "vocab_size": tokenizer.get_vocab_size(),
            "eos_token_id": eos_id,
            "dtype": "uint16",
            "byte_order": "little",
            "split_method": "sha256 of UTF-8 text; first 8 bytes big-endian modulo 100; 0 is validation",
            "splits": counts,
            "sources": {name: {"repo": source["repo"], "revision": source["revision"]}
                        for name, source in manifest["sources"].items()},
        }
        with (temp_dir / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
            file.write("\n")
        # Renaming a directory onto an existing nonempty directory fails, so
        # completed runs cannot be silently replaced.
        os.rename(temp_dir, output_dir)
    print(f"Prepared data saved to {output_dir}")
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("1K", "1M", "10M", "100M", "1B"))
    args = parser.parse_args()
    prepare(args.phase, PROJECT_DIR / "Data" / "downloads" / args.phase,
            PROJECT_DIR / "Data" / "prepared" / args.phase, TOKENIZER_PATH)


if __name__ == "__main__":
    main()
