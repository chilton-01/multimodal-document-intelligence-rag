import logging

from docint.models import Hit

log = logging.getLogger(__name__)


class Reranker:
    """FlashRank cross-encoder; falls back to fusion order if the model cannot load."""

    def __init__(
        self, enabled: bool = True, model: str = "ms-marco-TinyBERT-L-2-v2", blend: bool = False
    ) -> None:
        self._ranker = None
        self._failed = not enabled
        self._model = model
        self._blend = blend

    def _load(self):
        if self._ranker is None and not self._failed:
            try:
                from flashrank import Ranker

                self._ranker = Ranker(model_name=self._model, cache_dir="data/rerank_models")
            except Exception:
                log.exception("FlashRank unavailable; skipping rerank")
                self._failed = True
        return self._ranker

    @property
    def active(self) -> bool:
        return self._load() is not None

    def rerank(self, query: str, hits: list[Hit], top_k: int = 6) -> list[Hit]:
        ranker = self._load()
        if ranker is None or not hits:
            return hits[:top_k]
        from flashrank import RerankRequest

        passages = [{"id": i, "text": h.chunk.text} for i, h in enumerate(hits)]
        ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        if self._blend:  # reciprocal-rank fusion of retrieval order and cross-encoder order
            fused = {i: 1 / (60 + i + 1) for i in range(len(hits))}
            for rank, r in enumerate(ranked):
                fused[r["id"]] += 1 / (60 + rank + 1)
            order = sorted(fused, key=fused.get, reverse=True)
            return [Hit(hits[i].chunk, fused[i]) for i in order[:top_k]]
        return [Hit(hits[r["id"]].chunk, float(r["score"])) for r in ranked[:top_k]]
