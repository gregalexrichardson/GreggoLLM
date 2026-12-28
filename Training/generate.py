#!/usr/bin/env python3
"""Generate text from a checkpoint produced by Training/train.py."""

import argparse
import hashlib
import math
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from Model.model import LanguageModel, ModelConfig

TOKENIZER_PATH = PROJECT_DIR / "Tokenizer" / "tokenizer.json"


def load_model(checkpoint_path, device):
    # The training checkpoint contains tensors and basic Python values.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    with TOKENIZER_PATH.open("rb") as file:
        tokenizer_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if checkpoint["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("The tokenizer does not match the one used for this checkpoint.")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    config = ModelConfig(**checkpoint["model_config"])
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("The tokenizer vocabulary size does not match the model.")
    model = LanguageModel(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, tokenizer, checkpoint.get("step")


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens, temperature, top_k, device):
    token_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not token_ids:
        raise ValueError("The prompt must contain at least one token.")
    tokens = torch.tensor([token_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("The tokenizer does not have an <|eos|> token.")

    for _ in range(max_new_tokens):
        # The model only sees its most recent context_length tokens.
        context = tokens[:, -model.config.context_length:]
        logits, _ = model(context)
        next_logits = logits[:, -1, :]
        if temperature == 0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k is not None:
                k = min(top_k, next_logits.size(-1))
                cutoff = torch.topk(next_logits, k).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
            next_token = torch.multinomial(torch.softmax(next_logits, dim=-1), num_samples=1)
        if next_token.item() == eos_id:
            break
        tokens = torch.cat((tokens, next_token), dim=1)

    return tokenizer.decode(tokens[0].tolist(), skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="path to the training checkpoint")
    parser.add_argument("prompt", help="text to continue")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="sampling randomness; 0 chooses the highest-scoring token")
    parser.add_argument("--top-k", type=int, default=50,
                        help="sample only among the top k token scores")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, step = load_model(args.checkpoint, device)
    print(f"Checkpoint step: {step}; device: {device}", file=sys.stderr)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens,
                   args.temperature, args.top_k, device))


if __name__ == "__main__":
    main()
