"""Search inside files: extraction, chunking, incremental indexing, search, the tool."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from newgen.core.tool_registry import ToolError
from newgen.memory.file_index import FileContentSearchTool, FileIndex, chunk_text, extract_text

_VOCAB = ["budget", "goa", "trip", "flight", "recipe", "paneer", "python", "invoice", "hotel"]


def embed(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), len(_VOCAB)), dtype=np.float32)
    for i, text in enumerate(texts):
        low = text.lower()
        for j, word in enumerate(_VOCAB):
            if word in low:
                out[i, j] = 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "Documents"
    folder.mkdir()
    (folder / "trip.md").write_text("# Goa trip\n\nBudget: flights 9000, hotel 12000.\n", encoding="utf-8")
    (folder / "food.txt").write_text("Paneer recipe: marinate, grill, serve.", encoding="utf-8")
    (folder / "big.txt").write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    (folder / "photo.jpg").write_bytes(b"\xff\xd8")
    skipped = folder / "node_modules"
    skipped.mkdir()
    (skipped / "readme.md").write_text("goa budget", encoding="utf-8")
    return folder


def make_index(tmp_path, docs, **kw) -> FileIndex:
    return FileIndex(tmp_path / "memories.db", embed=embed, folders=[docs], **kw)


# ------------------------------------------------------------------ text


def test_chunks_are_bounded_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    assert len(chunks) > 10
    assert chunks[0].endswith(".")  # cut at a sentence end
    assert chunks[1][:15] in chunks[0][-60:] or chunks[1].split()[0] in chunks[0]  # overlap
    assert chunk_text("") == []


def test_extract_docx(tmp_path):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_paragraph("Goa trip budget")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "hotel", "12000"
    path = tmp_path / "plan.docx"
    doc.save(str(path))
    text = extract_text(path)
    assert "Goa trip budget" in text and "hotel | 12000" in text


def test_extract_pdf(tmp_path):
    pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=100)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 50 Td (Invoice for the Goa hotel) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    path = tmp_path / "invoice.pdf"
    with open(path, "wb") as f:
        writer.write(f)
    assert "Invoice for the Goa hotel" in extract_text(path)


# ------------------------------------------------------------------ indexing


def test_scan_indexes_only_what_it_should(tmp_path, docs):
    index = make_index(tmp_path, docs)
    counts = index.scan()
    assert counts["indexed"] == 2 and counts["skipped"] == 1  # trip.md, food.txt; big.txt too big
    assert index.stats()["files"] == 2
    assert index.scan()["indexed"] == 0  # nothing changed


def test_changed_and_deleted_files(tmp_path, docs):
    index = make_index(tmp_path, docs)
    index.scan()
    food = docs / "food.txt"
    food.write_text("Python invoice script notes.", encoding="utf-8")
    later = time.time() + 5
    os.utime(food, (later, later))
    assert index.scan()["indexed"] == 1
    assert index.search("invoice")[0]["name"] == "food.txt"
    assert index.search("paneer recipe") == []
    (docs / "trip.md").unlink()
    assert index.scan()["removed"] == 1
    assert index.search("goa budget") == []


def test_search_returns_best_passage_per_file(tmp_path, docs):
    index = make_index(tmp_path, docs)
    index.scan()
    hits = index.search("budget for the goa trip")
    assert [h["name"] for h in hits] == ["trip.md"]
    assert "Budget: flights 9000" in hits[0]["snippet"]
    assert hits[0]["path"].endswith("trip.md") and hits[0]["modified"]


def test_waits_until_the_model_is_ready(tmp_path, docs):
    ready = {"on": False}
    index = FileIndex(tmp_path / "m.db", embed=lambda t: embed(t) if ready["on"] else None, folders=[docs])
    assert index.scan()["indexed"] == 0 and index.last_scan is None
    ready["on"] = True
    assert index.scan()["indexed"] == 2 and index.last_scan is not None


def test_pauses_while_busy_and_stops(tmp_path, docs):
    index = make_index(tmp_path, docs, is_busy=lambda: True)
    index.stop()  # asked to stop while a task runs: gives up without indexing
    assert index.scan()["indexed"] == 0


def test_background_thread_indexes(tmp_path, docs):
    index = make_index(tmp_path, docs)
    index.start()
    try:
        for _ in range(100):
            if index.stats()["files"] == 2:
                break
            time.sleep(0.05)
        assert index.stats()["files"] == 2 and index.running
    finally:
        index.stop()


# ------------------------------------------------------------------ the tool


def test_tool_when_off_and_on(tmp_path, docs):
    holder = {"index": None}
    tool = FileContentSearchTool(lambda: holder["index"])
    with pytest.raises(ToolError, match="turn on"):
        tool.search("goa budget")
    holder["index"] = make_index(tmp_path, docs)
    holder["index"].scan()
    result = tool.search("goa budget")
    assert result.kind.value == "search" and result.data["hits"][0]["name"] == "trip.md"
    assert "trip.md (modified" in result.text and "Budget: flights 9000" in result.text


def test_kernel_switch(make_kernel, tmp_path, docs):
    kernel = make_kernel()
    kernel._semantic_memory._embedder = embed
    kernel.enable_file_index(True, folders=[docs])
    try:
        index = kernel._file_index
        assert index is not None and index.running
        for _ in range(100):
            if index.stats()["files"] == 2:
                break
            time.sleep(0.05)
        assert index.stats()["files"] == 2
    finally:
        kernel.enable_file_index(False)
    assert kernel._file_index is None
