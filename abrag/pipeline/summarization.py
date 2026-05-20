from answer_bucket_rag_full.abrag.pipeline.buckets import merge_answer_buckets_by_inclusion
from answer_bucket_rag_full.abrag.prompts import BUCKET_SYS, BUCKET_USER_TMPL
from answer_bucket_rag_full.abrag.utils.text import build_ctx_text_from_result


def collect_bucket_jobs(buckets, question, raw_ctxs, max_buckets, apg_doc=""):
    """Collect top bucket summarization jobs."""
    merged = merge_answer_buckets_by_inclusion(buckets)
    top = sorted(merged, key=lambda b: int(b.get("size", 0)), reverse=True)[:max_buckets]

    jobs = []
    for bucket in top:
        snippets = []
        for idx in bucket.get("member_indices", []) or []:
            if idx == -1 and apg_doc:
                snippets.append(apg_doc)
            elif 0 <= idx < len(raw_ctxs):
                text = raw_ctxs[idx].get("snippet") or raw_ctxs[idx].get("text") or build_ctx_text_from_result(raw_ctxs[idx])
                if text:
                    snippets.append(str(text).strip())

        if not snippets:
            continue

        jobs.append(
            {
                "question": question,
                "canonical": bucket.get("canonical_answer", "") or bucket.get("normalized_answer", ""),
                "variants": bucket.get("answer_variants", []) or [],
                "snippets": snippets,
                "member_indices": bucket.get("member_indices", []) or [],
                "bucket_size": len(bucket.get("member_indices", []) or []),
            }
        )
    return jobs


def summarize_bucket_jobs_batched(generator, jobs):
    """Generate evidence summaries for bucket jobs."""
    if not jobs:
        return []

    prompts = []
    for job in jobs:
        snippets_block = "\n".join(f"- {c}" for c in job["snippets"])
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

    outs = generator.generate_batch(prompts, max_new_tokens=256, do_sample=False)

    summaries = []
    for job, out in zip(jobs, outs):
        summaries.append(
            {
                "summary": out.strip(),
                "answer": job["canonical"],
                "answer_variants": job["variants"],
                "bucket_size": job["bucket_size"],
                "member_indices": job["member_indices"],
                "snippets": job["snippets"] if generator.args.store_snippets else None,
            }
        )
    return summaries
