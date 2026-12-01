import time
from dataclasses import dataclass, field
from pathlib import Path

from docint.config import Settings
from docint.embeddings.gemini import GeminiEmbedder
from docint.embeddings.sparse import Bm25Embedder
from docint.generation.answer import Generator
from docint.ingestion.parser import parse_pdf
from docint.models import Hit
from docint.observability.tracing import configure, observe, update_span
from docint.retrieval.rerank import Reranker
from docint.retrieval.store import VectorStore


@dataclass
class Answer:
    answer: str
    sources: list[Hit]
    stats: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.tracing = configure(settings)
        self.dense = GeminiEmbedder(settings)
        self.sparse = Bm25Embedder()
        self.store = VectorStore(settings)
        self.reranker = Reranker(
            settings.rerank_enabled, settings.rerank_model, settings.rerank_blend
        )
        self.generator = Generator(settings)

    @observe(name="ingest", capture_input=False, capture_output=False)
    def ingest_pdf(self, path: str | Path, doc_id: str) -> int:
        t0 = time.perf_counter()
        chunks = parse_pdf(path, doc_id, self.settings.chunk_size, self.settings.chunk_overlap)
        t1 = time.perf_counter()
        if chunks:
            texts = [c.text for c in chunks]
            dense = self.dense.embed_documents(texts)
            t2 = time.perf_counter()
            self.store.upsert(chunks, dense, self.sparse.embed_documents(texts))
            t3 = time.perf_counter()
            update_span(
                metadata={
                    "doc_id": doc_id,
                    "chunks": len(chunks),
                    "parse_ms": _ms(t1 - t0),
                    "embed_ms": _ms(t2 - t1),
                    "index_ms": _ms(t3 - t2),
                }
            )
        return len(chunks)

    @observe(name="retrieve", as_type="retriever", capture_input=False, capture_output=False)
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
            top = _balanced_top(hits, top_k, self.settings.min_per_doc)
        else:
            hits = self.store.hybrid_search(dense, sparse, limit=pool, doc_id=doc_id)
            top = self.reranker.rerank(question, hits, top_k=top_k)
        update_span(
            input=question if self.settings.trace_content else None,
            output=[
                {"doc_id": h.chunk.doc_id, "page": h.chunk.page, "kind": h.chunk.kind,
                 "score": round(h.score, 4)}
                for h in top
            ],
            metadata={"doc_id": doc_id, "top_k": top_k, "pool": pool, "docs_searched": len(docs)},
        )
        return top

    def rerank_pool(self, question, dense, sparse, pool, doc_id) -> list[Hit]:
        hits = self.store.hybrid_search(dense, sparse, limit=pool, doc_id=doc_id)
        return self.reranker.rerank(question, hits, top_k=len(hits))

    @observe(name="rag.query", capture_input=False, capture_output=False)
    def query(self, question: str, doc_id: str | None = None, top_k: int = 6) -> Answer:
        t0 = time.perf_counter()
        top = self.retrieve(question, doc_id, top_k)
        t1 = time.perf_counter()
        if not top:
            result = Answer("No relevant content found.", [], {"retrieve_ms": _ms(t1 - t0)})
        else:
            gen = self.generator.answer(question, top)
            t2 = time.perf_counter()
            stats = {
                "retrieve_ms": _ms(t1 - t0),
                "generate_ms": _ms(t2 - t1),
                "total_ms": _ms(t2 - t0),
                "input_tokens": gen.input_tokens,
                "output_tokens": gen.output_tokens,
                "cost_usd": round(gen.cost_usd, 6),
            }
            result = Answer(gen.text, top, stats)
        show = self.settings.trace_content
        update_span(
            input={"question": question} if show else None,
            output={"answer": result.answer} if show else None,
            metadata={"doc_id": doc_id, "top_k": top_k, **result.stats},
        )
        return result


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _balanced_top(hits: list[Hit], top_k: int, min_per_doc: int) -> list[Hit]:
    """Best top_k overall, but guarantee each document its `min_per_doc` best chunks."""
    ranked = sorted(hits, key=lambda h: h.score, reverse=True)
    chosen: list[Hit] = []
    for doc in {h.chunk.doc_id for h in ranked}:
        chosen += [h for h in ranked if h.chunk.doc_id == doc][:min_per_doc]
    chosen += [h for h in ranked if h not in chosen][: max(0, top_k - len(chosen))]
    return sorted(chosen, key=lambda h: h.score, reverse=True)
