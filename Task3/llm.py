"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, Groq, Gemini, Ollama...).
Returns the text plus token usage and pure API latency (rate-limit sleeps are NOT counted)."""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class LLM:
    def __init__(self):
        key = os.getenv("LLM_API_KEY")
        if not key or key == "paste_your_key_here":
            raise SystemExit("LLM_API_KEY missing. Copy .env.example to .env and add your key "
                             "(or run with --no-generation for retrieval-only metrics).")
        self.client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.judge_model = os.getenv("JUDGE_MODEL") or self.model
        self.min_interval = float(os.getenv("MIN_SECONDS_BETWEEN_CALLS", "2.5"))
        self._last = 0.0

    def chat(self, system: str, user: str, model: str | None = None, max_tokens: int = 500) -> dict:
        last_err = None
        for attempt in range(6):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(
                    model=model or self.model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=max_tokens,
                )
                latency = time.perf_counter() - t0
                self._last = time.time()
                u = r.usage
                return {
                    "text": (r.choices[0].message.content or "").strip(),
                    "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                    "latency": latency,
                }
            except Exception as e:  # rate limit / transient network error -> back off and retry
                last_err = e
                self._last = time.time()
                backoff = min(5 * 2 ** attempt, 60)
                print(f"  [LLM retry {attempt + 1}/6 in {backoff}s] {type(e).__name__}: {str(e)[:120]}")
                time.sleep(backoff)
        raise RuntimeError(f"LLM call failed after retries: {last_err}")
