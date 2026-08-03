#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

# Allow `python scripts/run_answer_bucket_rag.py ...` from a fresh clone
# without requiring the repository directory name to be a Python package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from abrag.models.generator import RAGGenerator
from abrag.pipeline.runner import run_answer_bucket_rag


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--search_answer", required=True)
    parser.add_argument("--outdir", required=True)

    parser.add_argument("--generator_model", default="google/gemma-2-2b-it")
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--eval_limit", type=int, default=None)

    # The paper uses all resulting buckets. A finite default is retained as a
    # safety bound, but it is raised from 5 to 20 and can be overridden.
    parser.add_argument("--max_buckets", type=int, default=20)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--store_snippets", type=int, default=0)

    parser.add_argument("--use_apg", type=int, default=1)
    parser.add_argument(
        "--apg_count",
        type=int,
        default=5,
        help="Number of APG generation calls per question when --use_apg=1.",
    )

    parser.add_argument("--max_snippets", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    args.store_snippets = bool(int(args.store_snippets))
    args.use_apg = bool(int(args.use_apg))

    if args.max_buckets <= 0:
        raise ValueError("--max_buckets must be a positive integer.")
    if args.apg_count < 0:
        raise ValueError("--apg_count must be zero or a positive integer.")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be a positive integer.")
    if args.max_snippets is not None and args.max_snippets <= 0:
        raise ValueError("--max_snippets must be a positive integer when provided.")

    generator = RAGGenerator(args)
    run_answer_bucket_rag(args, generator)


if __name__ == "__main__":
    main()
