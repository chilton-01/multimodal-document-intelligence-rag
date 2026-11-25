from google import genai
from google.genai import types

from docint.config import Settings
from docint.models import Hit

SYSTEM = (
    "You answer questions using only the numbered sources provided. "
    "Cite every claim with its source number in square brackets, e.g. [1][3]. "
    "If the sources do not contain the answer, say so instead of guessing. "
    "Tables are given as markdown."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[{i}] (doc {h.chunk.doc_id}, page {h.chunk.page}, {h.chunk.kind})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Sources:\n{sources}\n\nQuestion: {question}"


class Generator:
    def __init__(self, settings: Settings):
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=4)),
        )
        self._model = settings.gemini_model

    def answer(self, question: str, hits: list[Hit]) -> str:
        res = self._client.models.generate_content(
            model=self._model,
            contents=build_prompt(question, hits),
            config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1),
        )
        return res.text or ""
