#!/usr/bin/env python3
import argparse

from answer_bucket_rag_full.abrag.models.generator import RAGGenerator
from answer_bucket_rag_full.abrag.pipeline.runner import run_answer_bucket_rag


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--search_answer", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--generator_model", default="google/gemma-2-2b-it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval_limit", type=int, default=None)
    parser.add_argument("--max_buckets", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--store_snippets", type=int, default=0)
    parser.add_argument("--use_apg", type=int, default=1)
    parser.add_argument("--max_snippets", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.store_snippets = bool(int(args.store_snippets))
    args.use_apg = bool(int(args.use_apg))

    generator = RAGGenerator(args)
    run_answer_bucket_rag(args, generator)


if __name__ == "__main__":
    main()
