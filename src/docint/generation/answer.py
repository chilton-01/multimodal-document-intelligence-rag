from dataclasses import dataclass

from google import genai
from google.genai import types

from docint.config import Settings
from docint.models import Hit
from docint.observability.tracing import observe, update_generation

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


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Generator:
    def __init__(self, settings: Settings):
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=4)),
        )
        self._model = settings.gemini_model
        self._settings = settings

    @observe(name="generate", as_type="generation", capture_input=False, capture_output=False)
    def answer(self, question: str, hits: list[Hit]) -> Generation:
        prompt = build_prompt(question, hits)
        res = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1),
        )
        u = res.usage_metadata
        tokens_in = (u.prompt_token_count or 0) if u else 0
        # thinking tokens are billed as output
        tokens_out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
        cost_in = tokens_in * self._settings.price_input_per_mtok / 1e6
        cost_out = tokens_out * self._settings.price_output_per_mtok / 1e6
        text = res.text or ""
        update_generation(
            model=self._model,
            model_parameters={"temperature": 0.1},
            input=prompt if self._settings.trace_content else None,
            output=text if self._settings.trace_content else None,
            usage_details={"input": tokens_in, "output": tokens_out},
            cost_details={"input": cost_in, "output": cost_out},
        )
        return Generation(text, tokens_in, tokens_out, cost_in + cost_out)
