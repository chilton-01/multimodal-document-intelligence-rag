from docint.models import Chunk, Hit
from docint.pipeline import _balanced_top


def _hit(doc: str, page: int, score: float) -> Hit:
    return Hit(Chunk(doc, page, "text", f"{doc}-{page}"), score)


def test_balanced_top_guarantees_each_doc():
    hits = [_hit("bert", p, 1.0 - p / 100) for p in range(1, 9)] + [_hit("attn", 5, 0.1)]
    top = _balanced_top(hits, top_k=4, min_per_doc=1)
    assert {h.chunk.doc_id for h in top} == {"bert", "attn"}
    assert len(top) == 4


def test_balanced_top_is_score_ordered():
    hits = [_hit("a", 1, 0.2), _hit("b", 1, 0.9), _hit("a", 2, 0.5)]
    top = _balanced_top(hits, top_k=3, min_per_doc=1)
    assert [h.score for h in top] == sorted((h.score for h in top), reverse=True)
