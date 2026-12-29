"""Measure the original train.py loop without validation or disk writes."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train

original = train.get_batch
count = 0


def timed_batch(*args):
    global count, start
    if count == 3:
        train.torch.cuda.synchronize()
        start = time.perf_counter()
    count += 1
    return original(*args)


def report(*args):
    if count > 3:
        train.torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f"{count - 3} steps in {seconds:.3f}s, "
              f"{(count - 3) * 5120 / seconds:.0f} tokens/s")
    return 0.


if __name__ == "__main__":
    # Hide the original validation and save messages for operations we skipped.
    def log(message, **kwargs):
        if message.startswith("step 13/"):
            print(message.split(";")[0])
        elif message.startswith("Device"):
            print(message)

    train.print = log
    train.get_batch = timed_batch
    train.evaluate = report
    train.save_checkpoint = lambda *args: None
    with train.tempfile.TemporaryDirectory() as directory:
        sys.argv = [
            "train.py", "100M", "--max-steps", "13",
            "--checkpoint", str(Path(directory) / "unused.pt")]
        train.main()
