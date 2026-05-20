import re

from answer_bucket_rag_full.abrag.prompts import QA_SYS, QA_USER_TMPL
from answer_bucket_rag_full.abrag.utils.text import normalize_text


def extract_tagged_answer(text: str) -> str:
    """Extract final answer text from <answer> tags when present."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text or "", flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else (text or "").strip()


def build_final_qa_prompts(generator, questions, bucket_summaries_list):
    """Build final answer selection prompts and candidate lists."""
    prompts = []
    candidate_lists = []

    for question, bucket_summaries in zip(questions, bucket_summaries_list):
        candidates = [bs.get("answer", "") for bs in bucket_summaries if (bs.get("answer") or "").strip()]
        candidate_lists.append(candidates)

        bucket_summaries = sorted(bucket_summaries, key=lambda bs: int(bs.get("bucket_size", 0)))
        evidence_groups = ""
        for i, bs in enumerate(bucket_summaries, start=1):
            evidence_groups += (
                f"[Group {i}] Answer: {bs.get('answer', '')} "
                f"(sources={bs.get('bucket_size', 0)})\n{bs.get('summary', '')}\n\n"
            )

        cand_block = "\n".join(f"- {c}" for c in candidates) if candidates else "(none)"
        user_prompt = QA_USER_TMPL.format(
            question=question,
            candidates=cand_block,
            evidence_groups=evidence_groups.strip() or "(none)",
        )
        messages = [
            {"role": "system", "content": QA_SYS},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(generator.build_prompt(messages))

    return prompts, candidate_lists


def select_with_fallback(llm_answer: str, candidates: list[str]) -> str:
    """Map model output back to one of the candidates when possible."""
    tagged = extract_tagged_answer(llm_answer)
    a = normalize_text(tagged)
    if not a:
        return "I don't know"

    for c in candidates:
        nc = normalize_text(c)
        if nc and (a == nc or nc in a or a in nc):
            return c

    if "i dont know" in a or "i don't know" in (tagged or "").lower():
        return "I don't know"

    return tagged.strip()
