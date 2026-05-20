import os

import numpy as np
import torch
from tqdm.auto import tqdm

from answer_bucket_rag_full.abrag.data.io import load_json, save_json, detect_samples
from answer_bucket_rag_full.abrag.metrics import em_and_contains
from answer_bucket_rag_full.abrag.pipeline.apg import apg_is_usable, generate_apg_docs_batched
from answer_bucket_rag_full.abrag.pipeline.extraction import extract_answers_from_snippets_batched, build_answer_buckets_from_extractions
from answer_bucket_rag_full.abrag.pipeline.final_qa import build_final_qa_prompts, select_with_fallback
from answer_bucket_rag_full.abrag.pipeline.summarization import collect_bucket_jobs, summarize_bucket_jobs_batched
from answer_bucket_rag_full.abrag.utils.text import build_ctx_text_from_result, flatten_gold_answers


def get_search_contexts(search_item, max_snippets=None):
    """Return raw search contexts and rendered snippet texts."""
    for key in ("results", "contexts", "search_results"):
        if isinstance(search_item.get(key), list):
            raw_ctxs = search_item[key]
            break
    else:
        return [], []

    if max_snippets is not None:
        raw_ctxs = raw_ctxs[:max_snippets]

    snippets = []
    for res in raw_ctxs:
        text = build_ctx_text_from_result(res)
        if text:
            snippets.append(text)
    return raw_ctxs, snippets


def run_answer_bucket_rag(args, generator):
    """Run the full Answer-Bucket RAG pipeline and save evaluation output."""
    os.makedirs(args.outdir, exist_ok=True)

    data_samples = detect_samples(load_json(args.data))
    search_items = detect_samples(load_json(args.search_answer))

    n_total = min(len(data_samples), len(search_items))
    n_use = min(args.eval_limit, n_total) if args.eval_limit is not None else n_total

    print(f"[INFO] Evaluating {n_use}/{n_total} questions")
    print(f"[INFO] APG: {'ENABLED' if args.use_apg else 'DISABLED'}")
    print(f"[INFO] batch_size={args.batch_size}, max_buckets={args.max_buckets}")

    results = []
    em_list, contains_list = [], []
    batch_size = max(1, int(args.batch_size))

    for start in tqdm(range(0, n_use, batch_size), desc="Answer-Bucket RAG"):
        end = min(start + batch_size, n_use)
        gold_batch = data_samples[start:end]
        search_batch = search_items[start:end]

        questions = []
        gold_answers_list = []
        for gold, search in zip(gold_batch, search_batch):
            questions.append(gold.get("question") or search.get("question") or "")
            gold_answers_list.append(gold.get("answers", []) or [])

        if args.use_apg:
            apg_docs = [doc if apg_is_usable(doc) else "" for doc in generate_apg_docs_batched(generator, questions)]
        else:
            apg_docs = [""] * len(questions)

        bucket_summaries_list = []
        for search_item, question, apg_doc in zip(search_batch, questions, apg_docs):
            raw_ctxs, snippets = get_search_contexts(search_item, max_snippets=args.max_snippets)
            if not raw_ctxs:
                bucket_summaries_list.append([])
                continue

            extractions = extract_answers_from_snippets_batched(
                generator,
                question,
                snippets,
                include_apg=(args.use_apg and bool(apg_doc)),
                apg_doc=apg_doc,
            )
            buckets = build_answer_buckets_from_extractions(extractions)
            jobs = collect_bucket_jobs(buckets, question, raw_ctxs, args.max_buckets, apg_doc=apg_doc)
            bucket_summaries_list.append(summarize_bucket_jobs_batched(generator, jobs))

        final_prompts, candidate_lists = build_final_qa_prompts(generator, questions, bucket_summaries_list)

        final_outs = []
        for ps in range(0, len(final_prompts), batch_size):
            chunk = final_prompts[ps:ps + batch_size]
            final_outs.extend(generator.generate_batch(chunk, max_new_tokens=256, do_sample=False))

        for i_off in range(end - start):
            gold_answers = flatten_gold_answers(gold_answers_list[i_off])
            raw_pred = (final_outs[i_off] if i_off < len(final_outs) else "").strip()
            pred = select_with_fallback(raw_pred, candidate_lists[i_off])
            metrics = em_and_contains(pred, gold_answers)

            em_list.append(metrics["em"])
            contains_list.append(metrics["contains"])

            results.append(
                {
                    "idx": start + i_off,
                    "question": questions[i_off],
                    "answers": gold_answers,
                    "answers_flat": gold_answers,
                    "apg_doc": apg_docs[i_off] if args.use_apg else None,
                    "bucket_summaries": bucket_summaries_list[i_off],
                    "candidates": candidate_lists[i_off],
                    "raw_prediction": raw_pred,
                    "prediction": pred,
                    "metrics": metrics,
                }
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "num_eval": n_use,
        "max_buckets": args.max_buckets,
        "batch_size": args.batch_size,
        "use_apg": args.use_apg,
        "method": "llm_answer_extraction_with_apg" if args.use_apg else "llm_answer_extraction",
        "EM": float(np.mean(em_list) if em_list else 0.0),
        "Contains": float(np.mean(contains_list) if contains_list else 0.0),
    }

    out_path = os.path.join(args.outdir, "llm_answer_extraction.json")
    save_json({"summary": summary, "results": results}, out_path)

    print("\n===== Final Summary =====")
    print(summary)
    print(f"[INFO] Saved to: {out_path}")
    return summary
