"""Run the RAG evaluation for one or more retrieval configurations.

Usage examples:
    python evaluate.py                          # baseline vs hybrid_rerank (retrieval + generation + judge)
    python evaluate.py --configs all            # all 4 configs (ablation study)
    python evaluate.py --no-generation          # retrieval metrics only, no API key needed
"""
import argparse
import csv
import json
import statistics as st
import time
from pathlib import Path

import rag
from rag import norm

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

CONFIGS = {
    # naive setup: small chunks, no overlap, semantic search only
    "baseline":       dict(size=50, overlap=0,  mode="semantic", rerank=False),
    # improvement 1: bigger chunks + overlap (stops facts being cut at chunk borders)
    "overlap_chunks": dict(size=80, overlap=30, mode="semantic", rerank=False),
    # improvement 2: + hybrid BM25 keyword search fused with semantic search (RRF)
    "hybrid":         dict(size=80, overlap=30, mode="hybrid",   rerank=False),
    # improvement 3: + cross-encoder reranker on the top candidates
    "hybrid_rerank":  dict(size=80, overlap=30, mode="hybrid",   rerank=True),
}


def load_golden(docs):
    golden = json.loads((ROOT / "data" / "golden_dataset.json").read_text(encoding="utf-8"))
    for q in golden:  # sanity check: every evidence span must really exist in its source doc
        for ev in q["evidence"]:
            assert norm(ev) in norm(docs[q["source_doc"]]), f"{q['id']}: evidence not found in doc -> {ev!r}"
    return golden


def retrieval_metrics(evidence, top, k):
    """Hit@1, Hit@k, Recall@k and reciprocal rank. A chunk 'contains' evidence if the span is inside it."""
    texts = [norm(c.text) for c in top]
    ev = [norm(e) for e in evidence]
    covered_k = {i for i, e in enumerate(ev) if any(e in t for t in texts[:k])}
    first_rank = next((r + 1 for r, t in enumerate(texts) if any(e in t for e in ev)), None)
    return {
        "hit@1": float(any(e in texts[0] for e in ev)),
        f"hit@{k}": float(len(covered_k) > 0),
        f"recall@{k}": len(covered_k) / len(ev),
        "rr": 1.0 / first_rank if first_rank else 0.0,
    }


def diagnose(rec, evidence, all_chunks, k, generate):
    """Very small root-cause classifier used for the failure-analysis report."""
    if rec[f"recall@{k}"] < 1.0:
        ev = [norm(e) for e in evidence]
        split = any(not any(e in norm(c.text) for c in all_chunks) for e in ev)
        return ("Chunk-boundary split: the answer sentence is cut across two chunks, so no single chunk holds it"
                if split else
                "Ranking miss: the right chunk exists but was not in the top-K results")
    if generate and (rec["correctness"] <= 0.6 or rec["faithfulness"] < 1.0):
        return "Generation issue: right context retrieved, but the answer is wrong or not fully grounded"
    return ""


def run_config(name, cfg, docs, golden, k, llm, limit):
    chunks = rag.chunk_docs(docs, cfg["size"], cfg["overlap"])
    print(f"\n=== {name}: {len(chunks)} chunks | {cfg} ===")
    retriever = rag.Retriever(chunks, mode=cfg["mode"], rerank=cfg["rerank"])
    records, failures = [], []
    for q in golden[:limit]:
        t0 = time.perf_counter()
        top = retriever.search(q["question"], k=10)
        retr_ms = (time.perf_counter() - t0) * 1000
        rec = {"id": q["id"], "question": q["question"], "reference": q["answer"],
               "retrieved": [c.id for c in top[:k]], "retrieval_ms": retr_ms}
        rec.update(retrieval_metrics(q["evidence"], top, k))
        if llm:
            g = rag.generate_answer(llm, q["question"], top[:k])
            j = __import__("judge").judge_answer(llm, q["question"], q["answer"], top[:k], g["text"])
            rec.update(answer=g["text"], gen_ms=g["latency"] * 1000,
                       prompt_tokens=g["prompt_tokens"], completion_tokens=g["completion_tokens"],
                       faithfulness=j["faithfulness"], relevance=j["relevance"], correctness=j["correctness"])
        why = diagnose(rec, q["evidence"], chunks, k, bool(llm))
        if why:
            failures.append({"id": q["id"], "question": q["question"], "why": why, "rec": rec,
                             "evidence": q["evidence"], "top": [(c.id, c.text) for c in top[:k]]})
        records.append(rec)
        print(f"  {q['id']} hit@{k}={rec[f'hit@{k}']:.0f} rr={rec['rr']:.2f}"
              + (f" faith={rec['faithfulness']:.2f} corr={rec['correctness']:.1f}" if llm else ""))
    return records, failures


def summarize(records, k, generate):
    m = lambda key: st.mean(r[key] for r in records)
    s = {"hit@1": m("hit@1"), f"hit@{k}": m(f"hit@{k}"), f"recall@{k}": m(f"recall@{k}"), "mrr@10": m("rr"),
         "avg_retrieval_ms": m("retrieval_ms")}
    if generate:
        s.update(faithfulness=m("faithfulness"), relevance=m("relevance"), correctness=m("correctness"),
                 avg_gen_ms=m("gen_ms"), avg_total_ms=m("retrieval_ms") + m("gen_ms"),
                 avg_prompt_tokens=m("prompt_tokens"), avg_completion_tokens=m("completion_tokens"),
                 avg_total_tokens=m("prompt_tokens") + m("completion_tokens"))
    return s


def write_reports(summaries, all_records, all_failures, k, generate, llm):
    names = list(summaries)
    pct = lambda x: f"{x * 100:.1f}%"
    out = ["# Task 3 - RAG Evaluation Results\n"]
    if llm:
        out.append(f"Generator model: `{llm.model}` | Judge model: `{llm.judge_model}` | K = {k} | "
                   f"{len(next(iter(all_records.values())))} golden questions\n")
    out.append("## 1. Retrieval quality\n")
    out.append(f"| Config | Chunking | Search | Hit@1 | Hit@{k} | Recall@{k} | MRR@10 |\n|---|---|---|---|---|---|---|")
    for n in names:
        c, s = CONFIGS[n], summaries[n]
        search = c["mode"] + (" + rerank" if c["rerank"] else "")
        out.append(f"| {n} | {c['size']}w / {c['overlap']}w overlap | {search} | {pct(s['hit@1'])} | "
                   f"{pct(s[f'hit@{k}'])} | {pct(s[f'recall@{k}'])} | {s['mrr@10']:.3f} |")
    if generate:
        out.append("\n## 2. Answer quality (LLM-as-a-judge)\n")
        out.append("| Config | Faithfulness | Relevance | Correctness |\n|---|---|---|---|")
        for n in names:
            s = summaries[n]
            out.append(f"| {n} | {pct(s['faithfulness'])} | {pct(s['relevance'])} | {pct(s['correctness'])} |")
        out.append("\n## 3. Cost: latency & token usage (average per query)\n")
        out.append("| Config | Retrieval ms | Generation ms | Total ms | Prompt tokens | Completion tokens | Total tokens |"
                   "\n|---|---|---|---|---|---|---|")
        for n in names:
            s = summaries[n]
            out.append(f"| {n} | {s['avg_retrieval_ms']:.0f} | {s['avg_gen_ms']:.0f} | {s['avg_total_ms']:.0f} | "
                       f"{s['avg_prompt_tokens']:.0f} | {s['avg_completion_tokens']:.0f} | {s['avg_total_tokens']:.0f} |")
    if len(names) > 1:
        a, b = summaries[names[0]], summaries[names[-1]]
        keys = ["hit@1", f"hit@{k}", f"recall@{k}"] + (["faithfulness", "correctness"] if generate else [])
        out.append(f"\n## Before vs after (`{names[0]}` -> `{names[-1]}`)\n")
        out.append("| Metric | Before | After | Change |\n|---|---|---|---|")
        for key in keys:
            out.append(f"| {key} | {pct(a[key])} | {pct(b[key])} | {(b[key] - a[key]) * 100:+.1f} pts |")
        out.append(f"| mrr@10 | {a['mrr@10']:.3f} | {b['mrr@10']:.3f} | {b['mrr@10'] - a['mrr@10']:+.3f} |")
    (RESULTS / "comparison.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    fa = ["# Failure analysis\n",
          "Every question where the right evidence was not retrieved in the top-K, or the answer was wrong / "
          "not grounded. Use this to write the 'what failed and why' part of your report.\n"]
    for n in names:
        fa.append(f"\n## Config: `{n}` - {len(all_failures[n])} failing question(s)\n")
        for f in all_failures[n]:
            fa.append(f"### {f['id']}: {f['question']}\n- **Diagnosis:** {f['why']}\n"
                      f"- **Expected evidence:** {f['evidence']}")
            if "answer" in f["rec"]:
                fa.append(f"- **Model answer:** {f['rec']['answer']}  \n- **Reference:** {f['rec']['reference']}")
            fa.append("- **Top-K retrieved chunks:**")
            for cid, text in f["top"]:
                fa.append(f"  - `{cid}`: {text[:160]}...")
            fa.append("")
    (RESULTS / "failure_analysis.md").write_text("\n".join(fa), encoding="utf-8")

    rows = [dict(config=n, **r) for n in names for r in all_records[n]]
    keys = sorted({key for r in rows for key in r}, key=lambda x: (x not in ("config", "id", "question"), x))
    with open(RESULTS / "per_question.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "results.json").write_text(json.dumps(
        {"k": k, "summaries": summaries, "configs": {n: CONFIGS[n] for n in names}}, indent=2), encoding="utf-8")
    print("\n" + "\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="baseline,hybrid_rerank",
                    help="comma list from: " + ", ".join(CONFIGS) + " | or 'all'")
    ap.add_argument("--k", type=int, default=3, help="top-K chunks given to the LLM / used for Hit@K")
    ap.add_argument("--no-generation", action="store_true", help="retrieval metrics only (no API key needed)")
    ap.add_argument("--limit", type=int, default=None, help="only first N questions (quick test)")
    a = ap.parse_args()

    names = list(CONFIGS) if a.configs == "all" else [x.strip() for x in a.configs.split(",")]
    for n in names:
        if n not in CONFIGS:
            raise SystemExit(f"Unknown config {n!r}. Choose from {list(CONFIGS)}")
    RESULTS.mkdir(exist_ok=True)
    docs = rag.load_docs(ROOT / "data" / "docs")
    golden = load_golden(docs)
    llm = None
    if not a.no_generation:
        from llm import LLM
        llm = LLM()

    summaries, all_records, all_failures = {}, {}, {}
    for n in names:
        recs, fails = run_config(n, CONFIGS[n], docs, golden, a.k, llm, a.limit)
        summaries[n], all_records[n], all_failures[n] = summarize(recs, a.k, bool(llm)), recs, fails
    write_reports(summaries, all_records, all_failures, a.k, bool(llm), llm)


if __name__ == "__main__":
    main()
