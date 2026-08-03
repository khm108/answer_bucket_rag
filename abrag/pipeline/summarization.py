from abrag.pipeline.buckets import merge_answer_buckets_by_inclusion
from abrag.prompts import BUCKET_SYS, BUCKET_USER_TMPL
from abrag.utils.text import build_ctx_text_from_result


def _normalize_apg_docs(apg_docs=None, apg_doc=""):
    if apg_docs is not None:
        return [str(doc).strip() for doc in apg_docs if str(doc).strip()]
    if apg_doc:
        return [str(apg_doc).strip()]
    return []


def collect_bucket_jobs(
    buckets,
    question,
    raw_ctxs,
    max_buckets,
    apg_docs=None,
    apg_doc="",
):
    """Collect bucket summarization jobs."""
    if max_buckets is not None and max_buckets <= 0:
        raise ValueError("max_buckets must be positive when provided.")

    apg_docs = _normalize_apg_docs(apg_docs=apg_docs, apg_doc=apg_doc)
    merged = merge_answer_buckets_by_inclusion(buckets)
    ranked = sorted(
        merged,
        key=lambda bucket: int(bucket.get("size", 0)),
        reverse=True,
    )
    top_buckets = ranked if max_buckets is None else ranked[:max_buckets]

    jobs = []
    for bucket in top_buckets:
        snippets = []

        for source_index in bucket.get("member_indices", []) or []:
            source_index = int(source_index)

            if source_index < 0:
                apg_index = -source_index - 1
                if 0 <= apg_index < len(apg_docs):
                    text = apg_docs[apg_index]
                    if text:
                        snippets.append(text)
                continue

            if 0 <= source_index < len(raw_ctxs):
                raw_context = raw_ctxs[source_index]
                if isinstance(raw_context, dict):
                    text = (
                        raw_context.get("snippet")
                        or raw_context.get("text")
                        or raw_context.get("context")
                        or build_ctx_text_from_result(raw_context)
                    )
                else:
                    text = str(raw_context)

                if text:
                    snippets.append(str(text).strip())

        if not snippets:
            continue

        member_indices = bucket.get("member_indices", []) or []
        jobs.append(
            {
                "question": question,
                "canonical": (
                    bucket.get("canonical_answer", "")
                    or bucket.get("normalized_answer", "")
                ),
                "variants": bucket.get("answer_variants", []) or [],
                "snippets": snippets,
                "member_indices": member_indices,
                "bucket_size": len(member_indices),
            }
        )

    return jobs


def summarize_bucket_jobs_batched(generator, jobs):
    """Generate evidence summaries for bucket jobs."""
    if not jobs:
        return []

    prompts = []
    for job in jobs:
        snippets_block = "\n".join(f"- {context}" for context in job["snippets"])
        user_prompt = BUCKET_USER_TMPL.format(
            question=job["question"],
            canonical_answer=job["canonical"],
            snippets_block=snippets_block.strip(),
        )
        messages = [
            {"role": "system", "content": BUCKET_SYS},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(generator.build_prompt(messages))

    outputs = generator.generate_batch(
        prompts,
        max_new_tokens=256,
        do_sample=False,
    )

    summaries = []
    for job, output in zip(jobs, outputs):
        summaries.append(
            {
                "summary": output.strip(),
                "answer": job["canonical"],
                "answer_variants": job["variants"],
                "bucket_size": job["bucket_size"],
                "member_indices": job["member_indices"],
                "snippets": (
                    job["snippets"] if generator.args.store_snippets else None
                ),
            }
        )

    return summaries
