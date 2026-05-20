from answer_bucket_rag_full.abrag.prompts import APG_SYS, APG_USER_TMPL


def apg_is_usable(apg_text: str) -> bool:
    """Return False for empty outputs or direct 'I don't know' refusals."""
    t = (apg_text or "").strip()
    if not t:
        return False
    normalized = t.lower().strip()
    if normalized in ["i don't know", "i dont know", "i do not know"]:
        return False
    head = t[:50].lower()
    return not (head.startswith("i don't know") or head.startswith("i do not know"))


def generate_apg_docs_batched(generator, questions: list[str]) -> list[str]:
    """Generate one APG document for each question."""
    prompts = []
    for q in questions:
        messages = [
            {"role": "system", "content": APG_SYS},
            {"role": "user", "content": APG_USER_TMPL.format(question=q)},
        ]
        prompts.append(generator.build_prompt(messages))
    return generator.generate_batch(prompts, max_new_tokens=200, do_sample=False)
