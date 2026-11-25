# Architecture

## Pipeline

```mermaid
flowchart LR
    U[Upload PDF / image / PPTX] --> API[FastAPI async<br/>auth + rate limit]
    API --> P[Parser<br/>Unstructured + pdfplumber]
    API --> R[Page renderer<br/>PyMuPDF -> PNG]
    P --> C[Layout-aware chunks<br/>text / table / figure caption]
    C --> TE[Text embeddings<br/>Gemini embedding]
    C --> BM[BM25 sparse<br/>fastembed]
    R --> CP[ColPali worker<br/>A100 GPU]
    TE --> QC[(Qdrant: chunks<br/>dense + sparse)]
    BM --> QC
    CP --> QP[(Qdrant: pages<br/>multivector / MaxSim)]

    Q[Question] --> QE[Embed query<br/>dense + sparse + ColPali]
    QE --> QC
    QE --> QP
    QC --> F[RRF fusion]
    QP --> F
    F --> RR[Reranker<br/>FlashRank / Cohere]
    RR --> G[Gemini<br/>text chunks + page images]
    G --> A[Cited answer<br/>doc, page, bbox]
    A --> EV[RAGAS eval]
    API -.-> LF[Langfuse traces]
    G -.-> LF
    RR -.-> LF
```

## Key decisions

| Decision | Choice | Reason |
|---|---|---|
| Generator | `gemini-3.6-flash` (config) | `gemini-1.5-pro` and `gemini-2.5-pro` are retired or deprecated. The Gemini 4 models returned a zero free-tier quota on this key; `GEMINI_MODEL` is an env var, so it can change once billing is enabled. |
| Hybrid store | Qdrant, one collection for text (named `dense` + `sparse` vectors), one for pages (multivector) | Single DB for BM25 + dense + ColPali; RRF fusion in Qdrant or in app code. |
| BM25 | fastembed BM25 sparse vectors in Qdrant | Avoids a separate in-memory index that cannot persist or scale. |
| Text embeddings | `gemini-embedding-001` default, behind an interface | One API key; no OpenAI dependency. `text-embedding-3-small` is a drop-in alternative. |
| Visual retrieval | ColPali family (`colqwen2`) as a separate GPU worker | Needs the A100; keeps the API image CPU-only and deployable on HF Spaces. |
| Reranker | FlashRank (local) default, Cohere optional | No key needed to start. |
| Answer grounding | Send top text chunks plus the top page images to Gemini | Tables and charts that text extraction loses are still readable. |
| Citations | Every chunk and page carries `doc_id`, `page`, `bbox` | Answers cite `[doc, p.N]` and the UI can highlight the source. |

## Components (under `src/docint/`)

- `api/`: upload, query, status endpoints; API-key auth; per-key rate limit; async ingestion.
- `ingestion/`: parser, chunker, page renderer.
- `embeddings/`: `TextEmbedder`, `SparseEmbedder` and `PageEmbedder` interfaces; Gemini, fastembed and ColPali (local or remote) implementations.
- `retrieval/`: Qdrant stores, hybrid search, RRF fusion, reranker.
- `generation/`: Gemini client, prompt builder, citation parser.
- `evaluation/`: RAGAS runner over a golden set in `eval/`.
- `observability/`: Langfuse spans around parse, embed, retrieve, rerank and generate; cost and latency per query.
- `ui/`: Streamlit upload, chat, citations and metrics.

## Deployment topology

```mermaid
flowchart LR
    HF[HF Spaces: API + Streamlit<br/>CPU] --> QD[(Qdrant Cloud)]
    HF --> GM[Gemini API]
    HF --> LF[Langfuse Cloud]
    HF -- page images --> W[ColPali worker<br/>A100, dev/eval]
```

The public demo needs ColPali for ingestion. The A100 node is not publicly reachable, so for the
live demo either (a) pre-ingest a fixed demo corpus on the A100 into Qdrant Cloud and make uploads
use text-only retrieval, or (b) host the worker on a GPU service. Decide in Phase 5.

## Build phases

1. **Text baseline:** parse, chunk, dense + BM25 in Qdrant, Gemini answer with citations, FastAPI.
2. **Evaluation first:** golden set of 30-50 Q/A over messy docs; RAGAS faithfulness and answer relevance baseline.
3. **Reranking and tracing:** FlashRank/Cohere, Langfuse spans, cost per query.
4. **Visual retrieval:** ColPali worker, page collection, fusion, page images in the prompt; compare against baseline on table and chart questions.
5. **Hardening:** auth, rate limits, latency work (target under 8 s for 50 pages), Docker, deploy.

## Targets

| Metric | Target |
|---|---|
| RAGAS faithfulness | > 0.85 |
| RAGAS answer relevance | > 0.80 |
| 50-page ingestion | < 8 s |
