from abrag.prompts import APG_SYS, APG_USER_TMPL


def apg_is_usable(apg_text: str) -> bool:
    """Return False for empty outputs or direct 'I don't know' refusals."""
    text = (apg_text or "").strip()
    if not text:
        return False

    normalized = text.lower().strip()
    if normalized in {"i don't know", "i dont know", "i do not know"}:
        return False

    head = text[:50].lower()
    return not (
        head.startswith("i don't know")
        or head.startswith("i do not know")
    )


def generate_apg_docs_batched(
    generator,
    questions: list[str],
    apg_count: int = 5,
) -> list[list[str]]:
    """
    Execute APG `apg_count` times for each question.

    The return value has one list per question. Empty outputs and designated
    abstentions are removed, so each inner list can contain fewer than
    `apg_count` passages.
    """
    if apg_count < 0:
        raise ValueError("apg_count must be zero or a positive integer.")

    docs_by_question: list[list[str]] = [[] for _ in questions]
    if not questions or apg_count == 0:
        return docs_by_question

    prompts = []
    owners = []
    for question_index, question in enumerate(questions):
        messages = [
            {"role": "system", "content": APG_SYS},
            {
                "role": "user",
                "content": APG_USER_TMPL.format(question=question),
            },
        ]
        prompt = generator.build_prompt(messages)
        for _ in range(apg_count):
            prompts.append(prompt)
            owners.append(question_index)

    batch_size = max(1, int(generator.args.batch_size))
    outputs = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        outputs.extend(
            generator.generate_batch(
                chunk,
                max_new_tokens=200,
                do_sample=False,
            )
        )

    if len(outputs) != len(owners):
        raise RuntimeError(
            "APG generation returned an unexpected number of outputs: "
            f"expected {len(owners)}, received {len(outputs)}."
        )

    for owner, output in zip(owners, outputs):
        if apg_is_usable(output):
            docs_by_question[owner].append(output.strip())

    return docs_by_question
