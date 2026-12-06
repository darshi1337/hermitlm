"""Build paired source/target JSONL for the encoder-decoder trainer."""

import argparse
import json
from pathlib import Path


def convert(source: Path, target: Path, limit: int | None = None) -> int:
    count = 0
    with source.open(encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt, reply = row.get("input"), row.get("output")
            if not isinstance(prompt, str) or not isinstance(reply, str):
                continue
            writer.write(json.dumps({"source": prompt, "target": reply}, ensure_ascii=False) + "\n")
            count += 1
            if limit and count >= limit:
                break
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--eval", default="data/eval.jsonl")
    parser.add_argument("--train-out", default="data/seq2seq_train.jsonl")
    parser.add_argument("--eval-out", default="data/seq2seq_eval.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    train_rows = convert(Path(args.train), Path(args.train_out), args.limit)
    eval_rows = convert(Path(args.eval), Path(args.eval_out), args.limit)
    print(f"wrote {train_rows} train and {eval_rows} eval pairs")


if __name__ == "__main__":
    main()
