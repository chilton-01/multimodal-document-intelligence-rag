from fastembed import SparseTextEmbedding


class Bm25Embedder:
    def __init__(self) -> None:
        self._model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def embed_documents(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [(e.indices.tolist(), e.values.tolist()) for e in self._model.embed(texts)]

    def embed_query(self, text: str) -> tuple[list[int], list[float]]:
        e = next(iter(self._model.query_embed(text)))
        return e.indices.tolist(), e.values.tolist()
