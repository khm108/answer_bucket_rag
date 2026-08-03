import re

from abrag.prompts import QA_SYS, QA_USER_TMPL
from abrag.utils.text import normalize_text


def extract_tagged_answer(text: str) -> str:
    """Extract final answer text from <answer> tags when present."""
    match = re.search(
        r"<answer>\s*(.*?)\s*</answer>",
        text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else (text or "").strip()


def build_final_qa_prompts(generator, questions, bucket_summaries_list):
    """Build final answer selection prompts and candidate lists."""
    prompts = []
    candidate_lists = []

    for question, bucket_summaries in zip(
        questions,
        bucket_summaries_list,
    ):
        candidates = [
            summary.get("answer", "")
            for summary in bucket_summaries
            if (summary.get("answer") or "").strip()
        ]
        candidate_lists.append(candidates)

        bucket_summaries = sorted(
            bucket_summaries,
            key=lambda summary: int(summary.get("bucket_size", 0)),
        )

        evidence_groups = ""
        for index, summary in enumerate(bucket_summaries, start=1):
            evidence_groups += (
                f"[Group {index}] Answer: {summary.get('answer', '')} "
                f"(sources={summary.get('bucket_size', 0)})\n"
                f"{summary.get('summary', '')}\n\n"
            )

        candidate_block = (
            "\n".join(f"- {candidate}" for candidate in candidates)
            if candidates
            else "(none)"
        )

        user_prompt = QA_USER_TMPL.format(
            question=question,
            candidates=candidate_block,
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
    normalized_answer = normalize_text(tagged)
    if not normalized_answer:
        return "I don't know"

    for candidate in candidates:
        normalized_candidate = normalize_text(candidate)
        if normalized_candidate and (
            normalized_answer == normalized_candidate
            or normalized_candidate in normalized_answer
            or normalized_answer in normalized_candidate
        ):
            return candidate

    if (
        "i dont know" in normalized_answer
        or "i don't know" in (tagged or "").lower()
    ):
        return "I don't know"

    return tagged.strip()
