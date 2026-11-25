"""End-to-end smoke test: build a small PDF, ingest it, ask questions. Uses real Gemini calls."""

import tempfile
from pathlib import Path

import fitz  # PyMuPDF

from docint.config import Settings
from docint.pipeline import Pipeline

TEXT = (
    "Acme Corp Annual Report 2024\n\n"
    "Acme Corp was founded in 1987 in Austin, Texas. The company builds industrial sensors.\n\n"
    "Risk factors: supply chain disruption and rising component costs remain the largest risks.\n"
)
ROWS = [("Year", "Revenue (USD M)", "Net income (USD M)"), ("2022", "410", "38"),
        ("2023", "455", "47"), ("2024", "520", "61")]


def make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 250), TEXT, fontsize=11)
    y = 300
    for r in ROWS:
        for i, cell in enumerate(r):
            rect = fitz.Rect(50 + i * 170, y, 220 + i * 170, y + 24)
            page.draw_rect(rect)
            page.insert_textbox(rect, cell, fontsize=10)
        y += 24
    doc.save(path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pdf = Path(tmp) / "report.pdf"
        make_pdf(pdf)
        settings = Settings(qdrant_url="", qdrant_path=str(Path(tmp) / "qdrant"))
        pipe = Pipeline(settings)
        try:
            print("chunks:", pipe.ingest_pdf(pdf, "smoke"))
            for q in ["Where was Acme founded?", "What was net income in 2023?"]:
                res = pipe.query(q, doc_id="smoke")
                print(f"\nQ: {q}\nA: {res.answer}")
                for h in res.sources:
                    print(f"  - p.{h.chunk.page} {h.chunk.kind} score={h.score:.3f}")
        finally:
            pipe.store._client.close()
