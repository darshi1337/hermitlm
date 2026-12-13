"""CLI wrapper for hermitlm.training.checkpoint_averaging.average_checkpoints."""

import argparse

from hermitlm.training.checkpoint_averaging import average_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--out", default="checkpoints/model_averaged.pt")
    parser.add_argument("--weights", default=None, help="comma-separated weights")
    args = parser.parse_args()

    weights = [float(value) for value in args.weights.split(",")] if args.weights else None
    average_checkpoints(args.checkpoints, args.out, weights)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
