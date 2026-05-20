# Answer-Bucket RAG

This repository contains a modular version of the Answer-Bucket RAG pipeline.

## Prepare dataset samples

The initial setup is the TriviaQA dataset.

```bash
python scripts/prepare_dataset.py \
  --out data/processed/triviaqa_rc_web_valid_1000.json \
  --split validation \
  --seed 42 \
  --limit 1000
```

## Run Google CSE search

Create `.env` from `.env.example`.

```bash
python scripts/run_search.py \
  --inp data/processed/triviaqa_rc_web_valid_1000.json \
  --out data/search/triviaqa_rc_web_valid_1000_search20.json \
  --k 20 \
  --qps 4.0 \
  --resume
```

## Run Answer-Bucket RAG

```bash
python scripts/run_answer_bucket_rag.py \
  --data data/processed/triviaqa_rc_web_valid_1000.json \
  --search_answer data/search/triviaqa_rc_web_valid_1000_search20.json \
  --outdir outputs/triviaqa_qwen_ab \
  --generator_model Qwen/Qwen2.5-3B-Instruct \
  --batch_size 4 \
  --max_buckets 5 \
  --use_apg 1
```

## Output

The final result is saved as:

```text
outputs/.../llm_answer_extraction.json
```

The output keeps the existing format:

```json
{
  "summary": {},
  "results": []
}
```

## Main structure

```text
abrag/data/datasets/triviaqa.py      # TriviaQA sampling
abrag/data/search/google_cse.py      # Google CSE client
abrag/data/search/runner.py          # Search execution and resume
abrag/models/generator.py            # Model loading and batched generation
abrag/pipeline/                      # APG, extraction, buckets, summarization, final QA
scripts/                             # CLI entry points
```
