# Task 3: RAG Evaluation & Failure Debugging

## 1. Task kya keh raha hai (simple explanation)
Ek RAG system (documents -> chunks -> retrieve -> LLM answer) ko sirf 2-3 questions puchh ke "achha lag raha hai" nahi bolna.
Isko **numbers se naapna** hai:

| Checklist item | Is project me kahan |
|---|---|
| Golden dataset (15-20 QA + ground-truth chunk) | `data/golden_dataset.json` (18 questions; har ek ke saath answer, source doc aur `evidence` span) |
| Retrieval metrics (Hit Rate / Recall@K) | `evaluate.py` -> `retrieval_metrics()` (Hit@1, Hit@3, Recall@3, MRR) |
| Answer quality (faithfulness, relevance) | `judge.py` (LLM-as-a-judge; correctness bhi) |
| Retrieval improvement | `rag.py` + configs in `evaluate.py`: overlap chunks, hybrid BM25+semantic (RRF), cross-encoder reranker |
| Token usage + latency table | `results/comparison.md` (section 3) |
| Before/after proof | `results/comparison.md` ("Before vs after") |

**Ground truth mapping kaise kiya:** chunk IDs chunk-size badalne par badal jaate hain, isliye har question ke saath ek
`evidence` sentence/phrase store hai. Agar retrieved chunk ke andar wo phrase hai to wo **hit** hai. Isse alag-alag
chunk sizes ko fairly compare kar sakte hain.

**Metrics:**
- **Hit@K**: top-K chunks me kam se kam ek sahi chunk aaya? (1 ya 0, phir average)
- **Recall@K**: us question ke kitne evidence spans top-K me mile (q05 me 2 spans hain)
- **MRR**: sahi chunk kitna upar aaya (1/rank)
- **Faithfulness**: answer ke kitne claims retrieved context se supported hain (hallucination check)
- **Relevance**: answer question ka jawab de raha hai ya nahi (1-5 -> 0-1)
- **Correctness**: reference answer se match (1-5 -> 0-1)

**Configs (experiments):**
| Name | Chunking | Search |
|---|---|---|
| `baseline` | 50 words, no overlap | semantic only |
| `overlap_chunks` | 80 words, 30 overlap | semantic only |
| `hybrid` | 80 / 30 | semantic + BM25 (RRF) |
| `hybrid_rerank` | 80 / 30 | hybrid + cross-encoder reranker |

## 2. Project structure
```
rag-eval-task3/
  data/docs/*.txt          # knowledge base (8 policy docs of a fictional company)
  data/golden_dataset.json # 18 golden QA pairs
  rag.py                   # chunking, retrievers, generation
  llm.py                   # OpenAI-compatible API wrapper (tokens + latency)
  judge.py                 # LLM-as-a-judge
  evaluate.py              # runs everything, writes reports
  results/                 # generated: comparison.md, failure_analysis.md, per_question.csv, results.json
  requirements.txt, .env.example
```

## 3. Run karne ke steps

**Step 1 - Python check** (3.10+ chahiye): `python --version`

**Step 2 - Folder me jao aur virtual env banao**
```
cd rag-eval-task3
python -m venv venv
# Windows:        venv\Scripts\activate
# Mac/Linux:      source venv/bin/activate
```
**Step 3 - Install**
```
pip install -r requirements.txt
```
(pehli baar ~1-2 GB torch/model download hota hai, time lagega.)

**Step 4 - API key set karo** (generation + judge ke liye)
```
# Windows: copy .env.example .env      Mac/Linux: cp .env.example .env
```
`.env` kholo, `LLM_API_KEY` me apni key daalo. Free options: Groq ya Google Gemini (Option A/B).
Provider ka current free model name unki website pe check kar lena aur `LLM_MODEL` me daal dena.
Rate limit error aaye to `MIN_SECONDS_BETWEEN_CALLS` badha do (e.g. 5).

**Step 5 - Pehle bina API ke retrieval test (optional, free)**
```
python evaluate.py --configs all --no-generation
```
**Step 6 - Full run (baseline vs improved)**
```
python evaluate.py
```
Ablation (sabhi 4 configs, zyada API calls):
```
python evaluate.py --configs all
```
Chhota test: `python evaluate.py --limit 3`

**Step 7 - Results dekho** `results/` folder me:
- `comparison.md` -> retrieval table, quality table, latency/token table, before-vs-after (ye submit karo)
- `failure_analysis.md` -> kaun se questions fail hue aur kyun (chunk-boundary split / ranking miss / generation issue)
- `per_question.csv` -> har question ka detail

## 4. Submission me kya likhna hai
1. `comparison.md` ki tables copy karo (before/after + latency/token).
2. `failure_analysis.md` se 2-3 failures pick karke likho: kya fail hua, root cause, kis improvement ne fix kiya.
3. Short conclusion: e.g. "Hit@3 X% -> Y%, MRR a -> b, extra latency Z ms per query."
Apne actual numbers hi likhna jo tumhare run me aaye. Agar faithfulness me improvement nahi dikhe to bhi
retrieval improvement kaafi hai verification ke liye ("retrieval accuracy **or** groundedness").

## 5. Apna RAG project use karna ho to
`data/docs/` me apne .txt documents daalo aur `data/golden_dataset.json` me apne questions + `evidence` phrases
(document me exact-text jo answer contain karta hai). `evaluate.py` start me check karta hai ki evidence docs me
sach me exist karta hai.
