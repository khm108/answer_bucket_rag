from datasets import load_dataset

from abrag.data.schema import QASample


def dedup_list(values):
    """Remove duplicate strings while preserving order."""
    seen = set()
    out = []
    for value in values:
        if value is None:
            continue
        text = str(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def load_triviaqa_rc_web(
    split: str = "validation",
    seed: int = 42,
    limit: int | None = 1000,
):
    """Load TriviaQA rc.web and convert it to the common QA sample format."""
    dataset = load_dataset("mandarjoshi/trivia_qa", "rc.web", split=split)
    total = len(dataset)

    if seed is not None:
        dataset = dataset.shuffle(seed=seed)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    samples = []
    for example in dataset:
        answer = example.get("answer", {}) or {}
        candidates = []

        if isinstance(answer, dict):
            if answer.get("value"):
                candidates.append(answer["value"])
            aliases = answer.get("aliases", [])
            if isinstance(aliases, list):
                candidates.extend(alias for alias in aliases if alias)

        contexts = []
        search_results = example.get("search_results", []) or []
        if isinstance(search_results, list):
            for result in search_results:
                if isinstance(result, dict) and result.get("search_context"):
                    contexts.append(result["search_context"])

        samples.append(
            QASample(
                id=example.get("question_id", example.get("id")),
                question=example.get("question", ""),
                context=contexts,
                answers=dedup_list(candidates),
                meta={
                    "source": "trivia_qa",
                    "config": "rc.web",
                    "split": split,
                },
            )
        )

    return total, samples
