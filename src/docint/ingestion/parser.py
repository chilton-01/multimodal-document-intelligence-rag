from pathlib import Path

import pdfplumber

from docint.ingestion.chunker import chunk_text
from docint.models import Chunk


def _table_to_markdown(table: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in table if row]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def parse_pdf(
    path: str | Path, doc_id: str, size: int = 900, overlap: int = 150
) -> list[Chunk]:
    """Text chunks plus one markdown chunk per table, each tagged with its page number."""
    chunks: list[Chunk] = []
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                md = _table_to_markdown(table)
                if md:
                    chunks.append(Chunk(doc_id, page_no, "table", md))
            chunks.extend(chunk_text(page.extract_text() or "", doc_id, page_no, size, overlap))
    return chunks
