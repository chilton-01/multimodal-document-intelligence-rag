import re

from docint.models import Chunk


def chunk_text(
    text: str, doc_id: str, page: int, size: int = 900, overlap: int = 150
) -> list[Chunk]:
    """Pack paragraphs into ~size-char chunks, carrying `overlap` chars into the next chunk."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9])", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) + 1 > size:
            chunks.append(Chunk(doc_id, page, "text", buf))
            buf = buf[-overlap:] if overlap else ""
        buf = f"{buf} {para}".strip()
        while len(buf) > size * 2:  # a single oversized paragraph
            chunks.append(Chunk(doc_id, page, "text", buf[:size]))
            buf = buf[size - overlap :]
    if buf.strip():
        chunks.append(Chunk(doc_id, page, "text", buf))
    return chunks
