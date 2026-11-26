"""RAGAS (LLM-as-judge) scoring with Gemini as the judge."""

import asyncio
import logging

from google import genai
from google.genai import types
from ragas.embeddings.google_provider import GoogleEmbeddings
from ragas.llms.base import llm_factory
from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, Faithfulness

from docint.config import Settings

log = logging.getLogger(__name__)

METRICS = ("faithfulness", "answer_relevancy", "answer_correctness")


class RagasJudge:
    def __init__(self, settings: Settings, concurrency: int = 1, retries: int = 5):
        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=4)),
        )
        llm = llm_factory(
            settings.gemini_model, provider="google", client=client, adapter="instructor"
        )
        emb = GoogleEmbeddings(client=client, model=settings.gemini_embed_model)
        self._faith = Faithfulness(llm=llm)
        self._rel = AnswerRelevancy(llm=llm, embeddings=emb)
        self._corr = AnswerCorrectness(llm=llm, embeddings=emb)
        self._sem = asyncio.Semaphore(concurrency)
        self._retries = retries

    async def _call(self, name: str, coro_fn) -> float | None:
        async with self._sem:
            for attempt in range(1, self._retries + 1):
                try:
                    return float((await coro_fn()).value)
                except Exception as exc:  # free-tier 429s / transient errors
                    log.warning("%s failed (attempt %d/%d): %s", name, attempt, self._retries, exc)
                    await asyncio.sleep(30 * attempt)  # per-minute quota window
        return None

    async def score(
        self, question: str, answer: str, contexts: list[str], reference: str
    ) -> dict[str, float | None]:
        faith, rel, corr = await asyncio.gather(
            self._call(
                "faithfulness",
                lambda: self._faith.ascore(
                    user_input=question, response=answer, retrieved_contexts=contexts
                ),
            ),
            self._call(
                "answer_relevancy",
                lambda: self._rel.ascore(user_input=question, response=answer),
            ),
            self._call(
                "answer_correctness",
                lambda: self._corr.ascore(
                    user_input=question, response=answer, reference=reference
                ),
            ),
        )
        return {"faithfulness": faith, "answer_relevancy": rel, "answer_correctness": corr}
