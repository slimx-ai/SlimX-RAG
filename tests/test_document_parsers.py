"""Native structured parsing: page preservation, structure, and field cohesion.

The PDF test uses a faked ``PdfReader`` so it is deterministic and needs no binary
fixture; it still exercises the real page-loop, structuring, title inference and
header/footer removal logic.
"""

from __future__ import annotations

import importlib
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from slimx_rag.document import (
    DocumentSource,
    ElementType,
    PageType,
    ParserRegistry,
    UnsupportedDocumentError,
    detect_source_type,
    parse_document,
)
from slimx_rag.document.parsers import pdf as pdf_module
from slimx_rag.document.parsers.docx import DocxParser
from slimx_rag.document.parsers.pdf import PdfParser

# --- a deterministic, page-structured gallery (header + footer repeat on every page) ---
_PAGE_1 = "\n".join(
    [
        "LLM ARCHITECTURE GALLERY",
        "Model Index",
        "Kimi K2.5 2026-01-10",
        "Kimi K2.6 2026-02-20",
        "Kimi K2.7 2026-03-30",
        "GLM-5.1 2026-04-20",
        "CONFIDENTIAL",
    ]
)
_PAGE_2 = "\n".join(
    [
        "LLM ARCHITECTURE GALLERY",
        "Kimi K2.6",
        "SCALE",
        "1T total, 32B active",
        "CONTEXT TOKENS",
        "256,000",
        "ATTENTION",
        "61-MLA",
        "KEY DETAIL",
        "Uses the same text architecture as Kimi K2.5 with refined routing.",
        "CONFIDENTIAL",
    ]
)
_PAGE_3 = "\n".join(["LLM ARCHITECTURE GALLERY", "CONFIDENTIAL"])  # only header/footer


class _FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakeReader:
    def __init__(self, _stream: object) -> None:
        self.pages = [_FakePage(_PAGE_1), _FakePage(_PAGE_2), _FakePage(_PAGE_3)]


def _parse_pdf(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(pdf_module, "PdfReader", _FakeReader)
    src = DocumentSource(
        document_id="doc1",
        filename="gallery.pdf",
        mime_type="application/pdf",
        content=b"%PDF-1.4 fake",
    )
    return PdfParser().parse(src)


def test_pdf_preserves_pages_and_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _parse_pdf(monkeypatch)
    assert doc.source_type == "pdf"
    assert doc.parser_name == "native-pdf"
    assert doc.page_count == 3
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert doc.metadata["extraction_backend"] == "pypdf"
    assert doc.metadata["extraction_backend_version"]


def test_pdf_infers_page_title_and_type(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _parse_pdf(monkeypatch)
    page1, page2, page3 = doc.pages
    assert page1.page_type == PageType.TIMELINE  # index/timeline page
    assert page2.title == "Kimi K2.6"
    assert page2.page_type == PageType.FACT_SHEET
    assert page3.is_empty


def test_pdf_keeps_key_detail_label_with_value(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _parse_pdf(monkeypatch)
    page2 = doc.pages[1]
    fields = [e for e in page2.elements if e.element_type == ElementType.FIELD]
    key_detail = [f for f in fields if f.text.startswith("KEY DETAIL")]
    assert len(key_detail) == 1
    # The label and its actual sentence must live in ONE element (the reported failure).
    assert "refined routing" in key_detail[0].text
    # And every field element knows which page it belongs to.
    assert all(f.page_number == 2 for f in fields)


def test_pdf_strips_repeated_header_and_footer(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _parse_pdf(monkeypatch)
    all_text = "\n".join(e.text for e in doc.elements)
    assert "LLM ARCHITECTURE GALLERY" not in all_text
    assert "CONFIDENTIAL" not in all_text
    assert any("repeated header/footer" in w for w in doc.warnings)
    assert any("page 3" in w for w in doc.warnings)


def test_markdown_preserves_hierarchy_and_code() -> None:
    md = (
        "# Title\n\nIntro paragraph.\n\n## Section A\n\nText under A.\n\n"
        "```python\nprint('hi')\n```\n\n- item 1\n- item 2\n"
    )
    doc = parse_document(DocumentSource(document_id="d", filename="n.md", content=md))
    assert doc.title == "Title"
    headings = [e.text for e in doc.elements if e.element_type == ElementType.HEADING]
    assert headings == ["Title", "Section A"]
    code = [e for e in doc.elements if e.element_type == ElementType.CODE]
    assert code and "print('hi')" in code[0].text
    under_a = [e for e in doc.elements if e.text == "Text under A."][0]
    assert under_a.section_path == ("Title", "Section A")
    assert sum(1 for e in doc.elements if e.element_type == ElementType.LIST_ITEM) == 2


def test_text_parser_keeps_field_blocks() -> None:
    txt = "Some intro.\n\nKEY DETAIL\nThe answer is forty-two.\n"
    doc = parse_document(DocumentSource(document_id="d", filename="n.txt", content=txt))
    assert doc.source_type == "text"
    fields = [e for e in doc.elements if e.element_type == ElementType.FIELD]
    assert any("KEY DETAIL" in f.text and "forty-two" in f.text for f in fields)


def test_code_parser_splits_into_blocks() -> None:
    code = "import os\n\ndef foo():\n    return 1\n\ndef bar():\n    return 2\n"
    doc = parse_document(DocumentSource(document_id="d", filename="m.py", content=code))
    assert doc.source_type == "code"
    blocks = [e for e in doc.elements if e.element_type == ElementType.CODE]
    assert len(blocks) == 3
    assert blocks[1].text.startswith("def foo")
    assert blocks[0].metadata.get("language") == "python"


def _minimal_docx_bytes() -> bytes:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>My Title</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Section</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Body text.</w:t></w:r></w:p>"
        "<w:tbl><w:tr>"
        "<w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc>"
        "</w:tr></w:tbl>"
        "</w:body></w:document>"
    )
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_docx_footnotes_follow_only_their_referencing_paragraph_or_cell() -> None:
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = (
        '<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:footnoteReference w:id="10"/></w:r>'
        '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Limit</w:t><w:footnoteReference w:id="7"/>'
        '<w:footnoteReference w:id="7"/></w:r></w:p>'
    )
    cell = '<w:tc><w:p><w:r><w:t>Unit</w:t><w:footnoteReference w:id="8"/></w:r></w:p></w:tc>'
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{ns}"><w:body>{body}<w:tbl><w:tr>{cell}</w:tr></w:tbl></w:body></w:document>',
        )
        archive.writestr(
            "word/_rels/document.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'footnotes" Target="notes.xml"/></Relationships>',
        )
        archive.writestr(
            "word/notes.xml",
            f'<w:footnotes xmlns:w="{ns}">'
            '<w:footnote w:id="9"><w:p><w:r><w:t>Unreferenced</w:t></w:r></w:p></w:footnote>'
            '<w:footnote w:id="8"><w:p><w:r><w:t>kg</w:t></w:r></w:p></w:footnote>'
            '<w:footnote w:id="10"><w:p><w:r><w:t>Hidden reference</w:t></w:r></w:p></w:footnote>'
            '<w:footnote w:id="7"><w:p>'
            '<w:r><w:rPr><w:vanish w:val="true"/></w:rPr><w:t>Hidden text</w:t></w:r>'
            '<w:r><w:rPr><w:vanish w:val="off"/></w:rPr><w:t>Excludes VAT</w:t></w:r>'
            "</w:p></w:footnote>"
            "</w:footnotes>",
        )
    rows = DocxParser()._read_with_zip(buf.getvalue())
    assert [row[2] for row in rows] == ["Limit [Excludes VAT]", "Unit [kg]"]


def test_docx_wrapped_references_and_visible_runs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from fastapi.testclient import TestClient

    server = importlib.import_module("slimx_rag.server.app")

    # This minimal package exercises the ZIP reader even when python-docx is installed.
    monkeypatch.setitem(sys.modules, "docx", None)
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.jsonl"))
    monkeypatch.setenv("RAG_STATE_PATH", str(tmp_path / "index_state.json"))
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("RAG_INDEX_BACKEND", "local")
    monkeypatch.setenv("RAG_AUTH_TOKEN", "test-token")
    client = TestClient(server.app, headers={"Authorization": "Bearer test-token"})

    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{ns}"><w:body><w:p>'
            "<w:sdt><w:sdtContent><w:hyperlink><w:r><w:t>Tarif €</w:t><w:tab/><w:t>15</w:t>"
            '<w:footnoteReference w:id="1"/></w:r></w:hyperlink></w:sdtContent></w:sdt>'
            '<w:r><w:rPr><w:rStyle w:val="Child"/></w:rPr><w:t>Old</w:t><w:footnoteReference w:id="9"/></w:r>'
            '<w:del><w:r><w:t>Removed</w:t><w:footnoteReference w:id="8"/></w:r></w:del></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="Hidden"/></w:pPr><w:r><w:t>Hidden</w:t></w:r>'
            '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Visible</w:t></w:r></w:p>'
            "</w:body></w:document>",
        )
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        archive.writestr(
            "word/_rels/document.xml.rels",
            f'<Relationships><Relationship Type="{rel}/footnotes" Target="notes.xml"/>'
            f'<Relationship Type="{rel}/styles" Target="styles.xml"/></Relationships>',
        )
        archive.writestr(
            "word/styles.xml",
            f'<w:styles xmlns:w="{ns}"><w:style w:styleId="Hidden"><w:rPr><w:vanish/></w:rPr></w:style>'
            '<w:style w:styleId="Child"><w:basedOn w:val="Hidden"/></w:style></w:styles>',
        )
        archive.writestr(
            "word/notes.xml",
            f'<w:footnotes xmlns:w="{ns}"><w:footnote w:id="1"><w:p>'
            "<w:r><w:t>Excludes VAT</w:t><w:drawing><w:p><w:r><w:t>Box</w:t></w:r></w:p></w:drawing></w:r>"
            "<w:del><w:r><w:t>Retracted</w:t></w:r></w:del></w:p></w:footnote></w:footnotes>",
        )

    def index(**fields: str) -> dict:
        response = client.post(
            "/api/index/file",
            data={"workspace_id": "w", "document_id": "d", **fields},
            files={"file": ("quote.docx", buf.getvalue())},
        )
        assert response.status_code == 200
        assert all(secret not in response.text for secret in ("Removed", "Retracted", "Hidden", "Old", "Box"))
        return response.json()

    plain = index()
    assert "reader_text" not in plain
    expected = "Tarif €\t15 [Excludes VAT]\n\nVisible"
    projected = index(include_reader_text="true")
    assert projected.pop("reader_text") == expected
    assert "Excludes VAT" not in str(projected) + str(plain) + caplog.text
    assert plain["index_build_receipt"] == projected["index_build_receipt"]
    monkeypatch.setattr(server, "MAX_READER_BYTES", len(expected.encode()) - 1)
    assert "reader_text" not in index(include_reader_text="true")
    monkeypatch.setattr(server, "MAX_READER_BYTES", len(expected.encode()))
    assert index(include_reader_text="true")["reader_text"] == expected
    monkeypatch.setattr(server, "MAX_TEXT_CHARS", len(expected) - 1)
    assert "reader_text" not in index(include_reader_text="true")


@pytest.mark.parametrize("native", [False, True])
def test_docx_visible_table_rows_and_default_style(native: bool) -> None:
    docx = pytest.importorskip("docx")
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    document = docx.Document()
    normal = document.styles["Normal"]
    normal.element.set(qn("w:default"), "on")
    normal.font.hidden = True
    document.add_paragraph("Hidden by default")
    table = document.add_table(rows=3, cols=2)
    for row, label in zip(table.rows, ("Deleted row", "Current", "Total"), strict=True):
        row.cells[0].paragraphs[0].add_run(label).font.hidden = False
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:del"))
    table.cell(1, 1).paragraphs[0].add_run("Deleted cell").font.hidden = False
    table.cell(1, 1)._tc.get_or_add_tcPr().append(OxmlElement("w:cellDel"))
    table.cell(2, 0).merge(table.cell(2, 1))
    for node in (table.cell(1, 0)._tc, table.rows[2]._tr):
        control = OxmlElement("w:sdt")
        content = OxmlElement("w:sdtContent")
        control.append(content)
        node.addprevious(control)
        content.append(node)

    table = document.add_table(rows=2, cols=2)
    origin = table.cell(0, 0).merge(table.cell(1, 0))
    origin.paragraphs[0].add_run("Deleted origin").font.hidden = False
    table.cell(1, 1).paragraphs[0].add_run("Bottom").font.hidden = False
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:del"))

    buf = BytesIO()
    document.save(buf)
    reader = DocxParser()._read_with_python_docx if native else DocxParser()._read_with_zip
    expected = "Current\nTotal | Total" if native else "Current\nTotal"
    assert [row[2] for row in reader(buf.getvalue())] == [expected, " | Bottom"]


def test_docx_zip_fallback_preserves_headings_and_tables() -> None:
    parser = DocxParser()
    rows = parser._read_with_zip(_minimal_docx_bytes())
    doc = parser._build(
        DocumentSource(document_id="d", filename="f.docx"),
        rows,
        extraction={
            "backend": "zip-xml-fallback",
            "backend_version": "zip-xml-v1",
            "available": True,
        },
    )
    assert doc.title == "My Title"
    heads = [e.text for e in doc.elements if e.element_type in (ElementType.HEADING, ElementType.TITLE)]
    assert "Section" in heads
    tables = [e for e in doc.elements if e.element_type == ElementType.TABLE]
    assert tables and "A | B" in tables[0].text
    body = [e for e in doc.elements if e.text == "Body text."][0]
    assert body.section_path[-1] == "Section"
    assert doc.metadata == {
        "extraction_backend": "zip-xml-fallback",
        "extraction_backend_version": "zip-xml-v1",
    }


def test_docx_parse_records_effective_zip_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = DocxParser()

    def missing_python_docx(_data: bytes) -> list[tuple[ElementType, int | None, str]]:
        raise ImportError("python-docx unavailable")

    monkeypatch.setattr(parser, "_read_with_python_docx", missing_python_docx)
    doc = parser.parse(DocumentSource(document_id="d", filename="f.docx", content=_minimal_docx_bytes()))

    assert doc.metadata["extraction_backend"] == "zip-xml-fallback"
    assert doc.metadata["extraction_backend_version"] == "zip-xml-v1"


def test_detect_source_type_and_dispatch() -> None:
    assert detect_source_type("a.pdf", None) == "pdf"
    assert detect_source_type("a.docx", None) == "docx"
    assert detect_source_type("a.md", None) == "markdown"
    assert detect_source_type("a.py", None) == "code"
    assert detect_source_type("a.bin", "application/octet-stream") == "text"


def test_registry_raises_on_unsupported() -> None:
    registry = ParserRegistry()
    registry.register(PdfParser())  # only PDF; no catch-all text parser
    with pytest.raises(UnsupportedDocumentError):
        registry.parse(DocumentSource(document_id="d", filename="x.bin", content="hi"))


def test_repeated_units_and_qualifiers_remain_on_each_page(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = _FakeReader(None)
    reader.pages = [_FakePage(f"Weight (kg)\nLot {i} costs EUR 9\nExcludes VAT") for i in range(5)]
    monkeypatch.setattr(pdf_module, "PdfReader", lambda _: reader)
    doc = PdfParser().parse(DocumentSource(document_id="d", filename="units.pdf", content=b"%PDF"))
    assert [p.page_number for p in doc.pages if "Weight (kg)" in p.text and "Excludes VAT" in p.text] == [1, 2, 3, 4, 5]
