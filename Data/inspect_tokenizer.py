from pathlib import Path
from tokenizers import Tokenizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = PROJECT_DIR / "Tokenizer" / "tokenizer.json"

def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    print(f"Tokenizer: {TOKENIZER_PATH}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size():,}")

    print("\nSpecial token IDs:")
    for token in ("<|pad|>", "<|bos|>", "<|eos|>"):
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Missing special token: {token}")
        print(f"    {token}: {token_id}")
    text = "Hello, world! This is my first language model. Gibblegobble"
    encoding = tokenizer.encode(text, add_special_tokens=False)

    print(f"\nOriginal text: {text!r}")
    print(f"Tokens: {encoding.tokens}")
    print(f"Token IDs: {encoding.ids}")

    decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
    print(f"Decoded text: {decoded!r}")

    if decoded != text:
        raise ValueError("Tokenizer found trip did not reproduce the input.")

    print("\nRound-trip check passed.")

if __name__ == "__main__":
    main()
