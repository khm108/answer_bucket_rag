#!/usr/bin/env python3
import argparse

from answer_bucket_rag_full.abrag.data.datasets.triviaqa import load_triviaqa_rc_web
from answer_bucket_rag_full.abrag.data.io import save_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    limit = None if args.limit <= 0 else args.limit

    total, samples = load_triviaqa_rc_web(split=args.split, seed=args.seed, limit=limit)
    payload = {
        "dataset": "mandarjoshi/trivia_qa",
        "config": "rc.web",
        "split": args.split,
        "seed": args.seed,
        "num_total": total,
        "num_sampled": len(samples),
        "samples": [sample.to_dict() for sample in samples],
    }

    save_json(payload, args.out)
    print(f"[DONE] Saved {len(samples)} samples to {args.out}")


if __name__ == "__main__":
    main()
