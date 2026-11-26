import logging
import math
import time

from google import genai
from google.genai import errors, types

from docint.config import Settings

log = logging.getLogger(__name__)


class GeminiEmbedder:
    def __init__(self, settings: Settings):
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=4)),
        )
        self._model = settings.gemini_embed_model
        self._dim = settings.embed_dim

    def _embed_batch(self, batch: list[str], task_type: str):
        # Free tier allows ~100 embedded texts per minute; wait out 429s.
        for attempt in range(1, 6):
            try:
                return self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=self._dim
                    ),
                )
            except errors.ClientError as exc:
                if exc.code != 429 or attempt == 5:
                    raise
                log.warning("embedding quota hit; sleeping 35s (attempt %d/5)", attempt)
                time.sleep(35)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 50):
            res = self._embed_batch(texts[i : i + 50], task_type)
            out.extend(_normalize(e.values) for e in res.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def _normalize(v: list[float]) -> list[float]:
    # Truncated Matryoshka vectors are not unit length.
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]
