"""LLM-as-a-judge: faithfulness (groundedness), answer relevance, answer correctness."""
import json
import re

JUDGE_SYSTEM = "You are a strict, fair evaluator of RAG answers. Reply with a single JSON object and nothing else."

JUDGE_PROMPT = """Evaluate the ANSWER to the QUESTION.

QUESTION: {question}

REFERENCE ANSWER (ground truth): {reference}

RETRIEVED CONTEXT:
{context}

ANSWER TO EVALUATE: {answer}

Return JSON with exactly these keys:
{{
  "claims": [{{"claim": "<one atomic factual claim made in the ANSWER>", "supported": true or false}}],
  "relevance": <integer 1-5>,
  "correctness": <integer 1-5>
}}

Rules:
- "claims": split the ANSWER into atomic factual claims. "supported" is true ONLY if the claim is stated in or
  directly implied by the RETRIEVED CONTEXT (ignore your own world knowledge and ignore the reference answer here).
  If the ANSWER only says it does not know, use an empty list.
- "relevance": 5 = directly and fully addresses the QUESTION, 1 = off-topic. Judge relevance independent of correctness.
- "correctness": 5 = matches the REFERENCE ANSWER fully, 3 = partially correct, 1 = wrong or "I don't know"."""


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    return json.loads(m.group(0) if m else text)


def judge_answer(llm, question: str, reference: str, chunks, answer: str) -> dict:
    context = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, context=context, answer=answer)
    last = None
    for _ in range(3):
        r = llm.chat(JUDGE_SYSTEM, prompt, model=llm.judge_model, max_tokens=700)
        try:
            d = _parse_json(r["text"])
            claims = d.get("claims", []) or []
            supported = sum(1 for c in claims if c.get("supported") is True)
            faith = supported / len(claims) if claims else 1.0   # no claims => nothing unsupported
            return {
                "faithfulness": round(faith, 3),
                "relevance": max(1, min(5, int(d["relevance"]))) / 5,
                "correctness": max(1, min(5, int(d["correctness"]))) / 5,
                "claims": claims,
                "judge_tokens": r["prompt_tokens"] + r["completion_tokens"],
            }
        except Exception as e:
            last = e
    raise RuntimeError(f"Judge returned unparsable output 3 times: {last}")
