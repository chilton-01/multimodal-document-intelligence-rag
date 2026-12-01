import os
from types import SimpleNamespace

from docint.config import Settings
from docint.evaluation.run import ops_summary
from docint.generation.answer import Generator
from docint.models import Chunk, Hit
from docint.observability.tracing import configure
from docint.pipeline import Pipeline


def _hit() -> Hit:
    return Hit(Chunk(doc_id="d", page=1, kind="text", text="x"), 0.5)


def test_configure_is_noop_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)
    settings = Settings(_env_file=None, langfuse_public_key="", langfuse_secret_key="")
    assert configure(settings) is False
    assert os.environ["LANGFUSE_TRACING_ENABLED"] == "false"


def test_generator_reports_tokens_and_cost():
    usage = SimpleNamespace(
        prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=50
    )
    res = SimpleNamespace(text="ans [1]", usage_metadata=usage)
    gen = object.__new__(Generator)
    gen._model = "m"
    gen._settings = Settings(
        _env_file=None, price_input_per_mtok=1.0, price_output_per_mtok=4.0
    )
    gen._client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: res))
    out = gen.answer("q", [_hit()])
    assert (out.text, out.input_tokens, out.output_tokens) == ("ans [1]", 1000, 250)
    assert abs(out.cost_usd - (1000 * 1 + 250 * 4) / 1e6) < 1e-12


def test_query_returns_stats():
    pipe = object.__new__(Pipeline)
    pipe.settings = Settings(_env_file=None)
    pipe.retrieve = lambda q, d, k: [_hit()]
    pipe.generator = SimpleNamespace(
        answer=lambda q, h: SimpleNamespace(
            text="a", input_tokens=10, output_tokens=5, cost_usd=0.001
        )
    )
    res = pipe.query("q")
    assert res.answer == "a"
    assert res.stats["input_tokens"] == 10 and res.stats["cost_usd"] == 0.001
    assert res.stats["total_ms"] >= res.stats["generate_ms"]


def test_ops_summary():
    rows = [
        {"stats": {"total_ms": ms, "retrieve_ms": 10, "generate_ms": ms - 10,
                   "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.5}}
        for ms in (100, 200, 300)
    ] + [{"stats": {}}]
    s = ops_summary(rows)
    assert s["n"] == 3 and s["total_ms_p50"] == 200 and s["input_tokens"] == 300
    assert s["cost_usd"] == 1.5
    assert ops_summary([{"stats": {}}]) is None
