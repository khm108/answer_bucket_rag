APG_SYS = "You are a knowledgeable assistant that provides factual information."

APG_USER_TMPL = (
    "TASK:\n"
    "Write a brief factual background that would help answer the question.\n"
    "Do NOT guess. Use only widely known facts you are confident about.\n\n"
    "RULES:\n"
    "- Write 2-4 sentences.\n"
    "- Include specific names/dates/numbers ONLY if you are confident.\n"
    "- If the question is ambiguous, state the most common interpretation.\n"
    "- If you are not confident or have no relevant knowledge, output exactly: I don't know\n\n"
    "Question:\n{question}\n\nAnswer:"
)

ANSWER_EXTRACTION_SYS = "You answer questions based on the given context."

ANSWER_EXTRACTION_USER_TMPL = (
    "You will read a question and a context.\n"
    "1) Always output your best-guess short answer in <answer> your answer </answer>.\n"
    "- If you must infer, keep the final answer phrasing as close as possible to the context.\n"
    "2) Also output whether THIS context is actually helpful for answering the question.\n\n"
    "Rules for <quote>:\n"
    "- Output ONLY 'yes' or 'no' inside <quote>...</quote>\n"
    "- 'yes' ONLY if the context contains direct evidence OR a strong clue for your answer.\n"
    "- Otherwise output 'no'.\n"
    "- Do NOT add any other text.\n\n"
    "Question:\n{question}\n\nContext:\n{context}\n\n"
    "Output:\n<answer>...</answer>\n<quote>yes/no</quote>\n"
)

BUCKET_SYS = (
    "You write evidence-grounded summaries. "
    "You must only use the provided snippets and must not add new facts."
)

BUCKET_USER_TMPL = (
    "TASK:\n"
    "Write 2-3 short sentences that support the candidate answer using only the documents.\n"
    "This will be used as an evidence group for final answer selection.\n\n"
    "RULES:\n"
    "- Use only information stated in the snippets.\n"
    "- Do not add, infer, or assume new facts beyond the documents.\n"
    "- Keep it concise.\n\n"
    "Question:\n{question}\n\nCandidate Answer:\n{canonical_answer}\n\n"
    "Snippets:\n{snippets_block}\n\nOutput:"
)

QA_SYS = (
    "You are an answer selector. "
    "Your job is to choose exactly ONE answer from the provided candidate list, "
    "based only on the evidence groups."
)

QA_USER_TMPL = (
    "TASK:\n"
    "Select the best answer by choosing EXACTLY ONE candidate from the list.\n"
    "You are NOT allowed to invent a new answer.\n\n"
    "RULES:\n"
    "- You MUST choose exactly ONE candidate from the list.\n"
    "- Use ONLY the evidence groups provided.\n"
    "- Consider source count as STRONG evidence, but do NOT let it override correctness.\n"
    "- Primary criterion: semantic correctness, specificity, and directness to the question.\n"
    "- If multiple candidates are equally correct, use source count and consistency as tie-breakers.\n"
    "- Your explanation should compare top candidates and mention why one wins.\n\n"
    "Question:\n{question}\n\nCandidates:\n{candidates}\n\nEvidence Groups:\n{evidence_groups}\n\n"
    "Output Format:\nExplanation:\n<your detailed reasoning>\n\n<answer>EXACT_CANDIDATE_TEXT</answer>\n"
)
