# Multimodal Document Intelligence RAG

Upload a PDF, scanned image or PPTX and get cited answers. Handles tables, charts and figures
via ColPali visual retrieval plus BM25 + dense hybrid text retrieval, with RAGAS evaluation and
Langfuse tracing.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,rerank,ui]"
copy .env.example .env   # fill in GEMINI_API_KEY
docker compose up -d qdrant
uvicorn docint.api.main:app --reload
pytest
```

ColPali (`.[gpu]`) runs on the A100 node as a separate worker; see the architecture doc.
