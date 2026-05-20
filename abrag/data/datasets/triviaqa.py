from datasets import load_dataset

from answer_bucket_rag_full.abrag.data.schema import QASample


def dedup_list(values):
    """Remove duplicate strings while preserving order."""
    seen = set()
    out = []
    for v in values:
        if v is None:
            continue
        s = str(v)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_triviaqa_rc_web(split: str = "validation", seed: int = 42, limit: int | None = 1000):
    """Load TriviaQA rc.web and convert it to the common QA sample format."""
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.web", split=split)
    total = len(ds)

    if seed is not None:
        ds = ds.shuffle(seed=seed)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    samples = []
    for ex in ds:
        ans = ex.get("answer", {}) or {}
        candidates = []

        if isinstance(ans, dict):
            if ans.get("value"):
                candidates.append(ans["value"])
            aliases = ans.get("aliases", [])
            if isinstance(aliases, list):
                candidates.extend([a for a in aliases if a])

        contexts = []
        sr_list = ex.get("search_results", []) or []
        if isinstance(sr_list, list):
            for r in sr_list:
                if isinstance(r, dict) and r.get("search_context"):
                    contexts.append(r["search_context"])

        samples.append(
            QASample(
                id=ex.get("question_id", ex.get("id")),
                question=ex.get("question", ""),
                context=contexts,
                answers=dedup_list(candidates),
                meta={"source": "trivia_qa", "config": "rc.web", "split": split},
            )
        )

    return total, samples
