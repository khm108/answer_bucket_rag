import re
from collections import defaultdict

from abrag.prompts import ANSWER_EXTRACTION_SYS, ANSWER_EXTRACTION_USER_TMPL
from abrag.utils.text import normalize_answer


def extract_answer_from_output(text: str) -> str:
    """Extract <answer> only when <quote> is yes."""
    if not text:
        return ""

    support_match = re.search(
        r"<quote>\s*(.*?)\s*</quote>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if (
        not support_match
        or (support_match.group(1) or "").strip().lower() != "yes"
    ):
        return ""

    answer_match = re.search(
        r"<answer>\s*(.*?)\s*</answer>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not answer_match:
        return ""

    answer = answer_match.group(1).strip()
    lowered = answer.lower()
    if "don't know" in lowered or "do not know" in lowered:
        return ""

    return answer


def extract_answers_from_snippets_batched(
    generator,
    question,
    snippets,
    snippet_indices=None,
    include_apg=False,
    apg_docs=None,
    apg_doc="",
):
    """
    Extract answer candidates from external snippets and optional APG contexts.

    External contexts retain their indices in the original raw search-result
    list. APG contexts receive unique negative indices: -1, -2, ... .

    `apg_doc` is kept only for backward compatibility with older callers.
    """
    snippets = list(snippets or [])

    if snippet_indices is None:
        snippet_indices = list(range(len(snippets)))
    else:
        snippet_indices = list(snippet_indices)

    if len(snippets) != len(snippet_indices):
        raise ValueError(
            "snippets and snippet_indices must have the same length."
        )

    if apg_docs is None:
        apg_docs = [apg_doc] if apg_doc else []
    else:
        apg_docs = list(apg_docs)

    contexts: list[tuple[str, int]] = []
    if include_apg:
        for apg_index, document in enumerate(apg_docs):
            text = (document or "").strip()
            if text:
                contexts.append((text, -(apg_index + 1)))

    contexts.extend(
        (snippet, int(raw_index))
        for snippet, raw_index in zip(snippets, snippet_indices)
        if (snippet or "").strip()
    )

    if not contexts:
        return []

    prompts = []
    for context, _ in contexts:
        user_prompt = ANSWER_EXTRACTION_USER_TMPL.format(
            question=question,
            context=context,
        )
        messages = [
            {"role": "system", "content": ANSWER_EXTRACTION_SYS},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(generator.build_prompt(messages))

    outputs = []
    batch_size = max(1, int(generator.args.batch_size))
    for start in range(0, len(prompts), batch_size):
        outputs.extend(
            generator.generate_batch(
                prompts[start : start + batch_size],
                max_new_tokens=256,
            )
        )

    if len(outputs) != len(contexts):
        raise RuntimeError(
            "Answer extraction returned an unexpected number of outputs: "
            f"expected {len(contexts)}, received {len(outputs)}."
        )

    results = []
    for output, (_, source_index) in zip(outputs, contexts):
        answer = extract_answer_from_output(output)
        if answer:
            results.append((answer, source_index))

    return results


def build_answer_buckets_from_extractions(extractions):
    """Group extracted answers by normalized answer string."""
    answer_groups = defaultdict(list)

    for answer, source_index in extractions:
        normalized = normalize_answer(answer)
        if normalized:
            answer_groups[normalized].append(
                {
                    "raw_answer": answer,
                    "snippet_idx": int(source_index),
                }
            )

    buckets = []
    for normalized, items in answer_groups.items():
        buckets.append(
            {
                "normalized_answer": normalized,
                "raw_answers": [item["raw_answer"] for item in items],
                "member_indices": [item["snippet_idx"] for item in items],
                "size": len(items),
            }
        )

    return buckets
