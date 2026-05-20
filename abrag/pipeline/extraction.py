import re
from collections import defaultdict

from answer_bucket_rag_full.abrag.prompts import ANSWER_EXTRACTION_SYS, ANSWER_EXTRACTION_USER_TMPL
from answer_bucket_rag_full.abrag.utils.text import normalize_answer


def extract_answer_from_output(text: str) -> str:
    """Extract <answer> only when <quote> is yes."""
    if not text:
        return ""

    m_q = re.search(r"<quote>\s*(.*?)\s*</quote>", text, flags=re.DOTALL | re.IGNORECASE)
    if not m_q or (m_q.group(1) or "").strip().lower() != "yes":
        return ""

    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return ""

    ans = m.group(1).strip()
    low = ans.lower()
    if "don't know" in low or "do not know" in low:
        return ""
    return ans


def extract_answers_from_snippets_batched(generator, question, snippets, include_apg=False, apg_doc=""):
    """Extract answer candidates from snippets and optional APG context."""
    if not snippets and not (include_apg and apg_doc):
        return []

    contexts = []
    if include_apg and apg_doc:
        contexts.append((apg_doc, -1))
    contexts.extend((snippet, idx) for idx, snippet in enumerate(snippets))

    prompts = []
    for context, _ in contexts:
        user_prompt = ANSWER_EXTRACTION_USER_TMPL.format(question=question, context=context)
        messages = [
            {"role": "system", "content": ANSWER_EXTRACTION_SYS},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(generator.build_prompt(messages))

    outputs = []
    batch_size = max(1, int(generator.args.batch_size))
    for start in range(0, len(prompts), batch_size):
        outputs.extend(generator.generate_batch(prompts[start:start + batch_size], max_new_tokens=256))

    results = []
    for i, output in enumerate(outputs):
        answer = extract_answer_from_output(output)
        if answer:
            results.append((answer, contexts[i][1]))
    return results


def build_answer_buckets_from_extractions(extractions):
    """Group extracted answers by normalized answer string."""
    answer_groups = defaultdict(list)
    for answer, idx in extractions:
        normalized = normalize_answer(answer)
        if normalized:
            answer_groups[normalized].append({"raw_answer": answer, "snippet_idx": idx})

    buckets = []
    for normalized, items in answer_groups.items():
        buckets.append(
            {
                "normalized_answer": normalized,
                "raw_answers": [x["raw_answer"] for x in items],
                "member_indices": [x["snippet_idx"] for x in items],
                "size": len(items),
            }
        )
    return buckets
