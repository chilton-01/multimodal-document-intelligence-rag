from dataclasses import dataclass
from pathlib import Path

from docint.config import Settings
from docint.embeddings.gemini import GeminiEmbedder
from docint.embeddings.sparse import Bm25Embedder
from docint.generation.answer import Generator
from docint.ingestion.parser import parse_pdf
from docint.models import Hit
from docint.retrieval.rerank import Reranker
from docint.retrieval.store import VectorStore


@dataclass
class Answer:
    answer: str
    sources: list[Hit]


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dense = GeminiEmbedder(settings)
        self.sparse = Bm25Embedder()
        self.store = VectorStore(settings)
        self.reranker = Reranker(
            settings.rerank_enabled, settings.rerank_model, settings.rerank_blend
        )
        self.generator = Generator(settings)

    def ingest_pdf(self, path: str | Path, doc_id: str) -> int:
        chunks = parse_pdf(path, doc_id, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        self.store.upsert(
            chunks, self.dense.embed_documents(texts), self.sparse.embed_documents(texts)
        )
        return len(chunks)

    def retrieve(self, question: str, doc_id: str | None = None, top_k: int = 6) -> list[Hit]:
        dense = self.dense.embed_query(question)
        sparse = self.sparse.embed_query(question)
        pool = self.settings.retrieval_pool
        docs = [doc_id] if doc_id else []
        if not doc_id and self.settings.balance_docs:
            docs = self.store.doc_ids()
        if len(docs) > 1:
            hits = [
                h for d in docs for h in self.rerank_pool(question, dense, sparse, pool, d)
            ]
            return _balanced_top(hits, top_k, self.settings.min_per_doc)
        hits = self.store.hybrid_search(dense, sparse, limit=pool, doc_id=doc_id)
        return self.reranker.rerank(question, hits, top_k=top_k)

    def rerank_pool(self, question, dense, sparse, pool, doc_id) -> list[Hit]:
        hits = self.store.hybrid_search(dense, sparse, limit=pool, doc_id=doc_id)
        return self.reranker.rerank(question, hits, top_k=len(hits))

    def query(self, question: str, doc_id: str | None = None, top_k: int = 6) -> Answer:
        top = self.retrieve(question, doc_id, top_k)
        if not top:
            return Answer("No relevant content found.", [])
        return Answer(self.generator.answer(question, top), top)


def _balanced_top(hits: list[Hit], top_k: int, min_per_doc: int) -> list[Hit]:
    """Best top_k overall, but guarantee each document its `min_per_doc` best chunks."""
    ranked = sorted(hits, key=lambda h: h.score, reverse=True)
    chosen: list[Hit] = []
    for doc in {h.chunk.doc_id for h in ranked}:
        chosen += [h for h in ranked if h.chunk.doc_id == doc][:min_per_doc]
    chosen += [h for h in ranked if h not in chosen][: max(0, top_k - len(chosen))]
    return sorted(chosen, key=lambda h: h.score, reverse=True)
