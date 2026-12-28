from tokenizers import ByteLevelBPETokenizer
from pathlib import Path

data_dir = Path(__file__).resolve().parent / "Data"

tokenizer = ByteLevelBPETokenizer(
    add_prefix_space=False
)

tokenizer.train(
    files=[
        str(data_dir / "climbmix.txt"),
        str(data_dir / "stack_edu_python.txt")
    ],
    vocab_size=16384,
    min_frequency=2,
    special_tokens=[
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|user|>",
        "<|assistant|>",
        "<|system|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>"
    ]
)

tokenizer.save("./tokenizer.json")
