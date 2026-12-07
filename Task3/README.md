# RAG Evaluation & Failure Debugging

A small, reproducible framework that measures the retrieval and generation quality of a RAG (Retrieval-Augmented Generation) pipeline systematically, instead of relying on manual spot-checks. It builds a golden dataset, scores retrieval and answers automatically, debugs failures, and compares several retrieval improvements side by side, including latency and token cost.

## Highlights

- **Golden dataset** of 18 question-answer pairs, each mapped to ground-truth evidence in the source documents.
- **Retrieval metrics:** Hit@1, Hit@K, Recall@K and MRR.
- **Answer metrics (LLM-as-a-judge):** faithfulness (groundedness), relevance and correctness.
- **Four configurations** compared in an ablation study: baseline, overlapping chunks, hybrid search, and hybrid search with a reranker.
- **Cost tracking:** average latency and token usage per query.
- **Automatic failure analysis** that classifies each failed question by root cause.

## Results

All numbers below come from a single run with K = 3, 18 golden questions, and `gemini-flash-lite-latest` as both generator and judge.

### Retrieval quality and answer quality

| Config | Chunking | Search | Hit@1 | Hit@3 | Recall@3 | MRR@10 | Faithfulness | Relevance | Correctness |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 50 words, no overlap | semantic | 66.7% | 77.8% | 77.8% | 0.750 | 94.4% | 100.0% | 83.3% |
| overlap_chunks | 80 words, 30 overlap | semantic | 88.9% | 100.0% | 100.0% | 0.935 | 100.0% | 100.0% | 98.9% |
| hybrid | 80 words, 30 overlap | semantic + BM25 (RRF) | 94.4% | 100.0% | 100.0% | 0.972 | 100.0% | 100.0% | 100.0% |
| hybrid_rerank | 80 words, 30 overlap | hybrid + cross-encoder | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 98.9% |

### Cost (average per query)

| Config | Retrieval (ms) | Generation (ms) | Total (ms) | Prompt tokens | Completion tokens | Total tokens |
|---|---|---|---|---|---|---|
| baseline | 64 | 624 | 688 | 248 | 20 | 267 |
| overlap_chunks | 57 | 596 | 653 | 374 | 20 | 394 |
| hybrid | 79 | 670 | 749 | 373 | 21 | 394 |
| hybrid_rerank | 253 | 706 | 960 | 374 | 20 | 394 |

### Before vs after (`baseline` to `hybrid_rerank`)

| Metric | Before | After | Change |
|---|---|---|---|
| Hit@1 | 66.7% | 100.0% | +33.3 pts |
| Hit@3 | 77.8% | 100.0% | +22.2 pts |
| Recall@3 | 77.8% | 100.0% | +22.2 pts |
| MRR@10 | 0.750 | 1.000 | +0.250 |
| Faithfulness | 94.4% | 100.0% | +5.6 pts |
| Correctness | 83.3% | 98.9% | +15.6 pts |

### Key findings

1. **Chunking made the biggest difference.** Moving from 50-word chunks with no overlap to 80-word chunks with 30 words of overlap raised Hit@3 from 77.8% to 100% and fixed all four baseline failures.
2. **Hybrid search and the reranker improved ranking.** Hit@1 rose from 88.9% to 94.4% with BM25 and to 100% with the reranker.
3. **The improvements have a cost.** Larger chunks increased token usage by about 48% (267 to 394 tokens per query). The reranker added about 175 ms of retrieval latency compared with plain hybrid search.
4. **`hybrid` is the best cost/quality balance on this corpus.** It reaches 100% Hit@3 and 100% correctness with only 79 ms of retrieval time.

### Failure analysis (baseline)

The baseline failed on four questions. The full report is generated in `results/failure_analysis.md`.

| Question | Root cause | What happened |
|---|---|---|
| q04: office days | Ranking miss | The correct chunk existed but was not in the top 3, so the model answered "I don't know". |
| q08: claim deadline and app | Ranking miss | Only a fragment about late claims was retrieved, so the model answered "I don't know". |
| q09: approver above 25,000 rupees | Chunk-boundary split | The answer sentence was cut across two chunks, and the model answered "the manager", which is not supported by the context. |
| q17: referral bonus | Chunk-boundary split | The "after 3 months" condition was lost, so the answer was only partially correct. |

## How it works

```
documents -> chunking -> retriever (semantic / hybrid / + reranker) -> top-K chunks -> LLM answer -> judge
                                      |                                                    |
                              retrieval metrics                              faithfulness / relevance / correctness
```

**Ground-truth mapping.** Chunk IDs change whenever the chunk size changes, so each golden question stores one or more `evidence` spans (exact text from the source document). A retrieved chunk counts as a hit if it contains an evidence span. This keeps comparisons fair across chunking strategies. At start-up, `evaluate.py` verifies that every evidence span exists in its source document.

**Metrics.**

| Metric | Meaning |
|---|---|
| Hit@K | Whether at least one correct chunk appears in the top K results (averaged over questions). |
| Recall@K | Fraction of a question's evidence spans found in the top K results. |
| MRR@10 | Mean reciprocal rank of the first correct chunk within the top 10. |
| Faithfulness | Share of claims in the answer that are supported by the retrieved context. |
| Relevance | Whether the answer addresses the question (1-5, normalised to 0-1). |
| Correctness | Agreement with the reference answer (1-5, normalised to 0-1). |

**Retrieval components.**

- **Semantic search:** `sentence-transformers/all-MiniLM-L6-v2` embeddings with cosine similarity.
- **Keyword search:** BM25 (`rank-bm25`).
- **Hybrid fusion:** Reciprocal Rank Fusion (RRF) of the semantic and BM25 rankings.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` applied to the top candidates.

**Generation and judging.** Any OpenAI-compatible chat API can be used (OpenAI, Groq, Gemini, Ollama and others). The generator is instructed to answer only from the retrieved context. The judge splits each answer into atomic claims, checks each claim against the context, and scores relevance and correctness against the reference answer. Temperature is 0.

## Project structure

```
.
├── data/
│   ├── docs/                  # 8 policy documents (knowledge base)
│   └── golden_dataset.json    # 18 golden QA pairs with evidence spans
├── rag.py                     # chunking, retrievers, generation
├── llm.py                     # OpenAI-compatible API wrapper (tokens and latency)
├── judge.py                   # LLM-as-a-judge
├── evaluate.py                # runs experiments and writes reports
├── results/                   # ablation run: comparison.md, failure_analysis.md,
│                              #   per_question.csv, results.json
├── results_main/              # earlier run comparing baseline vs hybrid_rerank
├── requirements.txt
└── .env.example               # template for API settings
```

## Setup

**Requirements:** Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies (the first install downloads PyTorch and takes a few minutes)
pip install -r requirements.txt
```

**Configure the LLM** (needed for generation and judging; not needed for `--no-generation`).

```bash
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
```

Edit `.env` and set your own values. Keep only one provider block active.

```
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-flash-lite-latest
MIN_SECONDS_BETWEEN_CALLS=5
```

Notes:

- Provider base URLs and model names change over time. Check your provider's documentation and use a model that is available to your account. The results in this repository were produced with `gemini-flash-lite-latest`.
- Values in `.env` must not contain quotes or extra spaces, and each line must contain a single `NAME=value` pair.
- Never commit `.env`. It is listed in `.gitignore`.
- Increase `MIN_SECONDS_BETWEEN_CALLS` if you hit rate limits. Rate-limit errors are retried automatically.

## Usage

```bash
# Retrieval metrics only (no API key needed)
python evaluate.py --configs all --no-generation

# Baseline vs best configuration, with generation and judging (default)
python evaluate.py

# Full ablation across all four configurations
python evaluate.py --configs all

# Quick smoke test on the first 3 questions
python evaluate.py --limit 3

# Use a different K for Hit@K and for the number of chunks given to the LLM
python evaluate.py --k 5
```

Available configurations: `baseline`, `overlap_chunks`, `hybrid`, `hybrid_rerank`.

Each run overwrites the files in `results/`. Copy the folder first if you want to keep a previous run.

### Outputs

| File | Content |
|---|---|
| `results/comparison.md` | Retrieval table, answer-quality table, cost table, and before-vs-after summary. |
| `results/failure_analysis.md` | Every failing question with its diagnosis, expected evidence, model answer and retrieved chunks. |
| `results/per_question.csv` | Per-question metrics for every configuration. |
| `results/results.json` | Aggregated metrics and configuration details. |

## Using your own data

1. Replace the `.txt` files in `data/docs/` with your documents.
2. Edit `data/golden_dataset.json`. Each entry needs `id`, `question`, `answer`, `source_doc` and `evidence` (a list of exact text spans from the source document that contain the answer).
3. Run `python evaluate.py`. The script stops with a clear message if any evidence span is not found in its document.

Keep evidence spans shorter than the chunk overlap (30 words by default), so that a span is never cut in half in every chunk.

## Limitations

- The evaluation set is small (18 questions) and the corpus is small (16 chunks in the 80-word setup), so retrieving the right chunk in the top 3 is relatively easy. Results on larger corpora will differ.
- The same model generates and judges answers, so judge scores can carry bias. A stronger or different judge model can be set with `JUDGE_MODEL` in `.env`.
- LLM-judge scores vary slightly between runs (for example, relevance and the correctness of individual questions can change by a small amount), while retrieval metrics are deterministic. Small differences between configurations that retrieve identical chunks, such as the 1.1-point correctness gap between `hybrid` and `hybrid_rerank`, should be treated as judge noise.
- The corpus is a fictional company handbook, created so that the model cannot answer from prior knowledge and must rely on retrieval.
