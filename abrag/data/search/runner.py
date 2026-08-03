import time
from pathlib import Path

from abrag.data.io import save_json, write_jsonl_item


def run_search(
    samples,
    client,
    out_path,
    header=None,
    k: int = 20,
    qps: float = 4.0,
    start_offset: int = 0,
    flush_every: int = 50,
    resume_ids=None,
    existing_items=None,
):
    """Run search for QA samples and periodically write results."""
    out_path = Path(out_path)
    header = header or {}
    resume_ids = resume_ids or set()
    saved_items = list(existing_items or [])

    min_interval = 1.0 / max(0.1, qps)
    last_time = 0.0
    processed = 0

    def flush_json():
        payload = dict(header)
        payload["samples"] = saved_items
        payload["_search_meta"] = {
            "search_k": k,
            "num_samples_with_search": len(saved_items),
            "timestamp": int(time.time()),
        }
        save_json(payload, out_path)

    for index, sample in enumerate(samples):
        question = sample.get("question") or ""
        question_id = sample.get("id")
        key_id = (
            str(question_id)
            if question_id is not None
            else str(index + start_offset)
        )

        if key_id in resume_ids:
            continue

        elapsed = time.time() - last_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        last_time = time.time()

        obj = dict(sample)
        obj["_idx"] = index + start_offset
        obj["search_k"] = k
        obj["search_results"] = client.search(question, k=k)

        if out_path.suffix.lower() == ".jsonl":
            write_jsonl_item(out_path, obj)
        else:
            saved_items.append(obj)

        processed += 1
        if processed % 10 == 0:
            print(f"[PROG] processed={processed}/{len(samples)}")

        if (
            out_path.suffix.lower() != ".jsonl"
            and processed % flush_every == 0
        ):
            flush_json()

    if out_path.suffix.lower() != ".jsonl":
        flush_json()

    return processed
