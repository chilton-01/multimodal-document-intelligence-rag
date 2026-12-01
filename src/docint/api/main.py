import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from docint import __version__
from docint.config import get_settings
from docint.observability.tracing import flush
from docint.pipeline import Pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    if get_pipeline.cache_info().currsize and get_pipeline().tracing:
        flush()  # send buffered traces before the process exits


app = FastAPI(title="Multimodal Document Intelligence RAG", version=__version__, lifespan=lifespan)


@lru_cache
def get_pipeline() -> Pipeline:
    return Pipeline(get_settings())


class QueryRequest(BaseModel):
    question: str
    doc_id: str | None = None
    top_k: int = 6


class SourceOut(BaseModel):
    doc_id: str
    page: int
    kind: str
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    stats: dict = {}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/documents")
async def upload(file: UploadFile, pipeline: Pipeline = Depends(get_pipeline)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF is supported in this phase")
    doc_id = uuid.uuid4().hex[:12]
    dest = Path(get_settings().data_dir) / "uploads" / f"{doc_id}.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())
    n = await run_in_threadpool(pipeline.ingest_pdf, dest, doc_id)
    return {"doc_id": doc_id, "chunks": n}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, pipeline: Pipeline = Depends(get_pipeline)) -> QueryResponse:
    res = await run_in_threadpool(pipeline.query, req.question, req.doc_id, req.top_k)
    return QueryResponse(
        answer=res.answer,
        sources=[
            SourceOut(
                doc_id=h.chunk.doc_id,
                page=h.chunk.page,
                kind=h.chunk.kind,
                text=h.chunk.text,
                score=h.score,
            )
            for h in res.sources
        ],
        stats=res.stats,
    )
