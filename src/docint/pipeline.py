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
        self.dense = GeminiEmbedder(settings)
        self.sparse = Bm25Embedder()
        self.store = VectorStore(settings)
        self.reranker = Reranker()
        self.generator = Generator(settings)

    def ingest_pdf(self, path: str | Path, doc_id: str) -> int:
        chunks = parse_pdf(path, doc_id)
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        self.store.upsert(
            chunks, self.dense.embed_documents(texts), self.sparse.embed_documents(texts)
        )
        return len(chunks)

    def query(self, question: str, doc_id: str | None = None, top_k: int = 6) -> Answer:
        hits = self.store.hybrid_search(
            self.dense.embed_query(question),
            self.sparse.embed_query(question),
            limit=20,
            doc_id=doc_id,
        )
        top = self.reranker.rerank(question, hits, top_k=top_k)
        if not top:
            return Answer("No relevant content found.", [])
        return Answer(self.generator.answer(question, top), top)
