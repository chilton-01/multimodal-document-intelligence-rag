import uuid

from qdrant_client import QdrantClient, models

from docint.config import Settings
from docint.models import Chunk, Hit

COLLECTION = "chunks"


def _doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )


class VectorStore:
    def __init__(self, settings: Settings):
        if settings.qdrant_url:
            self._client = QdrantClient(
                url=settings.qdrant_url, api_key=settings.qdrant_api_key or None
            )
        else:
            self._client = QdrantClient(path=settings.qdrant_path)
        self._dim = settings.embed_dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(COLLECTION):
            return
        self._client.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=self._dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        self._client.create_payload_index(COLLECTION, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[tuple[list[int], list[float]]],
    ) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector={
                    "dense": d,
                    "sparse": models.SparseVector(indices=s[0], values=s[1]),
                },
                payload={"doc_id": c.doc_id, "page": c.page, "kind": c.kind, "text": c.text},
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), 64):
            self._client.upsert(COLLECTION, points[i : i + 64])

    def hybrid_search(
        self,
        dense: list[float],
        sparse: tuple[list[int], list[float]],
        limit: int = 20,
        doc_id: str | None = None,
    ) -> list[Hit]:
        flt = _doc_filter(doc_id) if doc_id else None
        res = self._client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=limit, filter=flt),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse[0], values=sparse[1]),
                    using="sparse",
                    limit=limit,
                    filter=flt,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [
            Hit(
                Chunk(
                    p.payload["doc_id"], p.payload["page"], p.payload["kind"], p.payload["text"]
                ),
                p.score,
            )
            for p in res.points
        ]

    def doc_ids(self) -> list[str]:
        ids: set[str] = set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                COLLECTION, limit=256, offset=offset, with_payload=["doc_id"], with_vectors=False
            )
            ids.update(p.payload["doc_id"] for p in points)
            if offset is None:
                return sorted(ids)

    def delete_document(self, doc_id: str) -> None:
        self._client.delete(COLLECTION, models.FilterSelector(filter=_doc_filter(doc_id)))
