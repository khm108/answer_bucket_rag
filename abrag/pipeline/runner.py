import os
from collections import defaultdict

import numpy as np
import torch
from tqdm.auto import tqdm

from abrag.data.io import detect_samples, load_json, save_json
from abrag.metrics import em_and_contains
from abrag.pipeline.apg import generate_apg_docs_batched
from abrag.pipeline.extraction import (
    build_answer_buckets_from_extractions,
    extract_answers_from_snippets_batched,
)
from abrag.pipeline.final_qa import build_final_qa_prompts, select_with_fallback
from abrag.pipeline.summarization import (
    collect_bucket_jobs,
    summarize_bucket_jobs_batched,
)
from abrag.utils.text import (
    build_ctx_text_from_result,
    flatten_gold_answers,
    normalize_text,
)


def get_search_contexts(search_item, max_snippets=None):
    """
    Return raw search contexts, rendered snippet texts, and raw indices.

    The third return value maps every rendered snippet back to its position in
    the unfiltered raw context list. This prevents index drift when a raw result
    has no usable title/snippet text and is skipped during rendering.
    """
    raw_ctxs = None
    for key in ("results", "contexts", "search_results"):
        if isinstance(search_item.get(key), list):
            raw_ctxs = search_item[key]
            break

    if raw_ctxs is None:
        return [], [], []

    if max_snippets is not None:
        raw_ctxs = raw_ctxs[:max_snippets]

    snippets = []
    raw_indices = []
    for raw_index, result in enumerate(raw_ctxs):
        if isinstance(result, dict):
            text = build_ctx_text_from_result(result)
        else:
            text = str(result).strip()

        if text:
            snippets.append(text)
            raw_indices.append(raw_index)

    return raw_ctxs, snippets, raw_indices


def _sample_id(sample):
    for key in ("id", "question_id", "qid", "_id"):
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _question_key(sample):
    return normalize_text(sample.get("question") or "")


def _build_unique_id_index(search_items):
    index = {}
    duplicate_ids = set()

    for position, item in enumerate(search_items):
        sample_id = _sample_id(item)
        if sample_id is None:
            continue
        if sample_id in index:
            duplicate_ids.add(sample_id)
        else:
            index[sample_id] = position

    if duplicate_ids:
        preview = ", ".join(sorted(duplicate_ids)[:10])
        raise ValueError(
            "Duplicate sample IDs were found in the search file: "
            f"{preview}"
        )

    return index


def _build_question_index(search_items):
    index = defaultdict(list)
    for position, item in enumerate(search_items):
        key = _question_key(item)
        if key:
            index[key].append(position)
    return index


def align_dataset_and_search(data_samples, search_items):
    """
    Align search records to dataset samples by ID, with question fallback.

    Positional zipping is intentionally avoided. Missing, duplicate, or
    conflicting records raise an error instead of silently pairing a question
    with another question's contexts.
    """
    search_by_id = _build_unique_id_index(search_items)
    search_by_question = _build_question_index(search_items)

    aligned = []
    used_search_positions = set()

    for data_position, data_item in enumerate(data_samples):
        data_id = _sample_id(data_item)
        data_question_key = _question_key(data_item)
        search_position = None

        if data_id is not None and data_id in search_by_id:
            search_position = search_by_id[data_id]
        elif data_question_key:
            available_positions = [
                position
                for position in search_by_question.get(data_question_key, [])
                if position not in used_search_positions
            ]
            if len(available_positions) == 1:
                search_position = available_positions[0]
            elif len(available_positions) > 1:
                raise ValueError(
                    "Question-based alignment is ambiguous because multiple "
                    "search records share the same normalized question: "
                    f"{data_item.get('question', '')!r}"
                )

        if search_position is None:
            raise ValueError(
                "No matching search record was found for dataset sample "
                f"position={data_position}, id={data_id!r}, "
                f"question={data_item.get('question', '')!r}."
            )

        if search_position in used_search_positions:
            raise ValueError(
                "The same search record would be assigned to more than one "
                f"dataset sample: search position {search_position}."
            )

        search_item = search_items[search_position]
        search_question_key = _question_key(search_item)
        if (
            data_question_key
            and search_question_key
            and data_question_key != search_question_key
        ):
            raise ValueError(
                "Dataset/search ID alignment produced different questions: "
                f"dataset={data_item.get('question', '')!r}, "
                f"search={search_item.get('question', '')!r}."
            )

        used_search_positions.add(search_position)
        aligned.append((data_item, search_item))

    unmatched_search = len(search_items) - len(used_search_positions)
    return aligned, unmatched_search


def run_answer_bucket_rag(args, generator):
    """Run the full Answer-Bucket RAG pipeline and save evaluation output."""
    os.makedirs(args.outdir, exist_ok=True)

    data_samples = detect_samples(load_json(args.data))
    search_items = detect_samples(load_json(args.search_answer))
    aligned_pairs, unmatched_search = align_dataset_and_search(
        data_samples,
        search_items,
    )

    if args.eval_limit is not None:
        if args.eval_limit < 0:
            raise ValueError("--eval_limit must be zero or a positive integer.")
        aligned_pairs = aligned_pairs[: args.eval_limit]

    n_use = len(aligned_pairs)

    print(f"[INFO] Evaluating {n_use}/{len(data_samples)} questions")
    if unmatched_search:
        print(
            f"[WARN] {unmatched_search} search records were not used because "
            "they did not correspond to the evaluated dataset samples."
        )
    print(f"[INFO] APG: {'ENABLED' if args.use_apg else 'DISABLED'}")
    print(
        f"[INFO] apg_count={args.apg_count if args.use_apg else 0}, "
        f"batch_size={args.batch_size}, max_buckets={args.max_buckets}"
    )

    results = []
    em_list = []
    contains_list = []
    batch_size = max(1, int(args.batch_size))

    for start in tqdm(
        range(0, n_use, batch_size),
        desc="Answer-Bucket RAG",
    ):
        end = min(start + batch_size, n_use)
        pair_batch = aligned_pairs[start:end]
        gold_batch = [pair[0] for pair in pair_batch]
        search_batch = [pair[1] for pair in pair_batch]

        questions = []
        gold_answers_list = []
        for gold, search in pair_batch:
            questions.append(gold.get("question") or search.get("question") or "")
            gold_answers_list.append(gold.get("answers", []) or [])

        if args.use_apg and args.apg_count > 0:
            apg_docs_batch = generate_apg_docs_batched(
                generator,
                questions,
                apg_count=args.apg_count,
            )
        else:
            apg_docs_batch = [[] for _ in questions]

        bucket_summaries_list = []
        for search_item, question, apg_docs in zip(
            search_batch,
            questions,
            apg_docs_batch,
        ):
            raw_ctxs, snippets, raw_indices = get_search_contexts(
                search_item,
                max_snippets=args.max_snippets,
            )

            if not snippets and not apg_docs:
                bucket_summaries_list.append([])
                continue

            extractions = extract_answers_from_snippets_batched(
                generator,
                question,
                snippets,
                snippet_indices=raw_indices,
                include_apg=(args.use_apg and bool(apg_docs)),
                apg_docs=apg_docs,
            )

            buckets = build_answer_buckets_from_extractions(extractions)
            jobs = collect_bucket_jobs(
                buckets,
                question,
                raw_ctxs,
                args.max_buckets,
                apg_docs=apg_docs,
            )
            bucket_summaries_list.append(
                summarize_bucket_jobs_batched(generator, jobs)
            )

        final_prompts, candidate_lists = build_final_qa_prompts(
            generator,
            questions,
            bucket_summaries_list,
        )

        final_outputs = []
        for prompt_start in range(0, len(final_prompts), batch_size):
            chunk = final_prompts[prompt_start : prompt_start + batch_size]
            final_outputs.extend(
                generator.generate_batch(
                    chunk,
                    max_new_tokens=256,
                    do_sample=False,
                )
            )

        for offset in range(end - start):
            gold_answers = flatten_gold_answers(gold_answers_list[offset])
            raw_prediction = (
                final_outputs[offset] if offset < len(final_outputs) else ""
            ).strip()
            prediction = select_with_fallback(
                raw_prediction,
                candidate_lists[offset],
            )
            metrics = em_and_contains(prediction, gold_answers)

            em_list.append(metrics["em"])
            contains_list.append(metrics["contains"])

            result_apg_docs = apg_docs_batch[offset] if args.use_apg else None
            results.append(
                {
                    "idx": start + offset,
                    "sample_id": _sample_id(gold_batch[offset]),
                    "question": questions[offset],
                    "answers": gold_answers,
                    "answers_flat": gold_answers,
                    # Keep the singular field for compatibility with older
                    # result readers while adding the complete list.
                    "apg_doc": (
                        result_apg_docs[0]
                        if result_apg_docs
                        else None
                    ),
                    "apg_docs": result_apg_docs,
                    "bucket_summaries": bucket_summaries_list[offset],
                    "candidates": candidate_lists[offset],
                    "raw_prediction": raw_prediction,
                    "prediction": prediction,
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
        "apg_count": args.apg_count if args.use_apg else 0,
        "alignment": "id_then_normalized_question",
        "method": (
            "llm_answer_extraction_with_apg"
            if args.use_apg
            else "llm_answer_extraction"
        ),
        "EM": float(np.mean(em_list) if em_list else 0.0),
        "Contains": float(
            np.mean(contains_list) if contains_list else 0.0
        ),
    }

    out_path = os.path.join(args.outdir, "llm_answer_extraction.json")
    save_json({"summary": summary, "results": results}, out_path)

    print("\n===== Final Summary =====")
    print(summary)
    print(f"[INFO] Saved to: {out_path}")

    return summary
