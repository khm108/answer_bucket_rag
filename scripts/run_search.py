#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from abrag.data.io import load_existing_items, read_qa_json
from abrag.data.search.google_cse import GoogleCSEClient
from abrag.data.search.runner import run_search


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--qps", type=float, default=4.0)
    parser.add_argument("--flush_every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--env", default=".env")
    return parser.parse_args()


def main():
    args = parse_args()
    load_dotenv(args.env, override=True)

    key = os.getenv("GOOGLE_CSE_KEY", "")
    cx = os.getenv("GOOGLE_CSE_CX", "")
    if not key or not cx:
        raise RuntimeError("Missing GOOGLE_CSE_KEY or GOOGLE_CSE_CX.")

    header, rows = read_qa_json(args.inp)
    total = len(rows)
    end = total if args.limit == 0 else min(total, args.start + args.limit)
    rows = rows[args.start:end]

    existing_items, resume_ids = (
        load_existing_items(args.out) if args.resume else ([], set())
    )

    client = GoogleCSEClient(key=key, cx=cx)

    print(f"[INFO] Loaded {len(rows)} questions from total {total}")
    print(
        f"[INFO] Existing output has {len(existing_items)} samples. "
        f"Resume={args.resume}"
    )

    processed = run_search(
        samples=rows,
        client=client,
        out_path=args.out,
        header=header,
        k=args.k,
        qps=args.qps,
        start_offset=args.start,
        flush_every=args.flush_every,
        resume_ids=resume_ids,
        existing_items=existing_items,
    )

    print(f"[DONE] wrote results to {args.out} (processed {processed} questions)")


if __name__ == "__main__":
    main()
