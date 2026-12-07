# Task 3 - RAG Evaluation Results

Generator model: `gemini-flash-lite-latest` | Judge model: `gemini-flash-lite-latest` | K = 3 | 18 golden questions

## 1. Retrieval quality

| Config | Chunking | Search | Hit@1 | Hit@3 | Recall@3 | MRR@10 |
|---|---|---|---|---|---|---|
| baseline | 50w / 0w overlap | semantic | 66.7% | 77.8% | 77.8% | 0.750 |
| hybrid_rerank | 80w / 30w overlap | hybrid + rerank | 100.0% | 100.0% | 100.0% | 1.000 |

## 2. Answer quality (LLM-as-a-judge)

| Config | Faithfulness | Relevance | Correctness |
|---|---|---|---|
| baseline | 94.4% | 95.6% | 83.3% |
| hybrid_rerank | 100.0% | 100.0% | 98.9% |

## 3. Cost: latency & token usage (average per query)

| Config | Retrieval ms | Generation ms | Total ms | Prompt tokens | Completion tokens | Total tokens |
|---|---|---|---|---|---|---|
| baseline | 71 | 688 | 760 | 248 | 20 | 267 |
| hybrid_rerank | 265 | 708 | 973 | 374 | 21 | 395 |

## Before vs after (`baseline` -> `hybrid_rerank`)

| Metric | Before | After | Change |
|---|---|---|---|
| hit@1 | 66.7% | 100.0% | +33.3 pts |
| hit@3 | 77.8% | 100.0% | +22.2 pts |
| recall@3 | 77.8% | 100.0% | +22.2 pts |
| faithfulness | 94.4% | 100.0% | +5.6 pts |
| correctness | 83.3% | 98.9% | +15.6 pts |
| mrr@10 | 0.750 | 1.000 | +0.250 |
