from docint.generation.answer import build_prompt
from docint.ingestion.chunker import chunk_text
from docint.ingestion.parser import _table_to_markdown
from docint.models import Chunk, Hit


def test_chunk_text_respects_size_and_page():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, "d1", 3, size=500, overlap=50)
    assert len(chunks) > 1
    assert all(c.page == 3 and c.doc_id == "d1" for c in chunks)
    assert all(len(c.text) <= 1100 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("   \n\n ", "d", 1) == []


def test_table_to_markdown():
    md = _table_to_markdown([["Year", "Revenue"], ["2023", "10"], ["2024", None]])
    assert md.splitlines()[0] == "| Year | Revenue |"
    assert "| 2024 |  |" in md


def test_table_needs_header_and_row():
    assert _table_to_markdown([["only header"]]) == ""


def test_chunk_id_is_stable():
    assert Chunk("d", 1, "text", "hello").chunk_id == Chunk("d", 1, "text", "hello").chunk_id


def test_prompt_numbers_sources_with_pages():
    prompt = build_prompt("Q?", [Hit(Chunk("d1", 7, "table", "| a |"), 1.0)])
    assert "[1] (doc d1, page 7, table)" in prompt
    assert prompt.endswith("Question: Q?")
