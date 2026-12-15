"""Native DOCX parser: preserves paragraph order, heading styles, and tables.

Uses ``python-docx`` (the ``doc`` extra) when available, iterating the document body in
order so headings, paragraphs and tables keep their original sequence. Falls back to a
dependency-free zip + XML reader that still preserves paragraph order, heading styles and
table text, so the parser works even without the optional dependency.
"""

from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from ..model import DocumentSource, ElementType, PageType, ParsedDocument, ParsedElement, ParsedPage
from ..parser import DocumentParseError
from ..structure import detect_source_type

PARSER_NAME = "native-docx"
PARSER_VERSION = "2"

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_HEADING_LEVEL = re.compile(r"heading\s*(\d)", re.IGNORECASE)


def _python_docx_signature() -> dict[str, object]:
    try:
        import docx  # type: ignore
        from docx.table import Table as _Table  # type: ignore
        from docx.text.paragraph import Paragraph as _Paragraph  # type: ignore
    except ImportError:
        return {"backend": "zip-xml-fallback", "backend_version": "zip-xml-v1", "available": True}
    # Import the same concrete readers used by ``_read_with_python_docx``. Binding them to
    # throwaway names makes the availability signature describe the effective parse path,
    # not merely the top-level package import.
    del _Table, _Paragraph
    try:
        backend_version = version("python-docx")
    except PackageNotFoundError:
        backend_version = str(getattr(docx, "__version__", "unknown"))
    return {"backend": "python-docx", "backend_version": backend_version, "available": True}


def extraction_signature() -> dict[str, object]:
    return _python_docx_signature()


def _as_bytes(source: DocumentSource) -> bytes:
    content = source.content
    if isinstance(content, bytes):
        return content
    if isinstance(content, str):
        return content.encode("utf-8", errors="ignore")
    raise DocumentParseError("DOCX source has no byte content")


def _style_to_element(style_name: str | None) -> tuple[ElementType, int | None]:
    if not style_name:
        return ElementType.PARAGRAPH, None
    if style_name.strip().lower() == "title":
        return ElementType.TITLE, 0
    m = _HEADING_LEVEL.search(style_name)
    if m:
        return ElementType.HEADING, int(m.group(1))
    return ElementType.PARAGRAPH, None


def _note_parts(runs: Iterable[ET.Element], name: str) -> Iterator[ET.Element]:
    # Only direct run formatting is available in both readers.
    for run in runs:
        hidden = run.find(f"{{{_W}}}rPr/{{{_W}}}vanish")
        if hidden is None or hidden.get(f"{{{_W}}}val", "").lower() in {"0", "false", "off"}:
            yield from run.findall(f"{{{_W}}}{name}")


def _footnotes(archive: ZipFile) -> dict[str, str]:
    rels = "word/_rels/document.xml.rels"
    if rels not in archive.namelist():
        return {}
    for rel in ET.fromstring(archive.read(rels)):
        if rel.get("Type") != "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes":
            continue
        if rel.get("TargetMode", "Internal") != "Internal":
            continue
        path = posixpath.normpath(posixpath.join("/word", rel.attrib["Target"])).lstrip("/")
        root = ET.fromstring(archive.read(path))
        return {
            note.attrib[f"{{{_W}}}id"]: " ".join(
                "".join(t.text or "" for t in _note_parts(p.iter(f"{{{_W}}}r"), "t"))
                for p in note.iter(f"{{{_W}}}p")
            ).strip()
            for note in root.findall(f"{{{_W}}}footnote")
            if note.get(f"{{{_W}}}type", "normal") == "normal"
        }
    return {}


def _with_notes(text: str, paragraph: ET.Element, notes: dict[str, str]) -> str:
    for ref in _note_parts(paragraph.findall(f"{{{_W}}}r"), "footnoteReference"):
        key = ref.get(f"{{{_W}}}id", "")
        note = notes.get(key)
        if note is None:
            raise DocumentParseError("Unresolved DOCX footnote")
        if note:
            text += f" [{note}]"
            notes[key] = ""  # A repeated reference must not amplify a large note.
    return text.strip()


class DocxParser:
    name = PARSER_NAME
    version = PARSER_VERSION

    def extraction_signature(self) -> dict[str, object]:
        return extraction_signature()

    def supports(self, source: DocumentSource) -> bool:
        return detect_source_type(source.filename, source.mime_type) == "docx"

    def parse(self, source: DocumentSource) -> ParsedDocument:
        data = _as_bytes(source)
        try:
            rows = self._read_with_python_docx(data)
            extraction = self.extraction_signature()
        except ImportError:
            rows = self._read_with_zip(data)
            extraction = {
                "backend": "zip-xml-fallback",
                "backend_version": "zip-xml-v1",
                "available": True,
            }
        return self._build(source, rows, extraction=extraction)

    # rows: list of (ElementType, level|None, text)
    def _read_with_python_docx(self, data: bytes) -> list[tuple[ElementType, int | None, str]]:
        import docx  # type: ignore
        from docx.table import Table  # type: ignore
        from docx.text.paragraph import Paragraph  # type: ignore

        try:
            with ZipFile(BytesIO(data)) as archive:
                notes = _footnotes(archive)
        except (BadZipFile, KeyError, ET.ParseError) as exc:
            raise DocumentParseError("Invalid DOCX footnotes") from exc
        document = docx.Document(BytesIO(data))
        body = document.element.body
        out: list[tuple[ElementType, int | None, str]] = []
        for child in body.iterchildren():
            tag = child.tag.split("}")[-1]
            if tag == "p":
                para = Paragraph(child, document)
                text = _with_notes(para.text, child, notes)
                if not text:
                    continue
                style = para.style.name if para.style is not None else None
                el_type, level = _style_to_element(style)
                out.append((el_type, level, text))
            elif tag == "tbl":
                table = Table(child, document)
                rows_text = [
                    " | ".join(
                        "\n".join(_with_notes(p.text, p._p, notes) for p in cell.paragraphs) for cell in row.cells
                    )
                    for row in table.rows
                ]
                text = "\n".join(r for r in rows_text if r.strip())
                if text:
                    out.append((ElementType.TABLE, None, text))
        return out

    def _read_with_zip(self, data: bytes) -> list[tuple[ElementType, int | None, str]]:
        try:
            with ZipFile(BytesIO(data)) as archive:
                document_xml = archive.read("word/document.xml")
                notes = _footnotes(archive)
        except (BadZipFile, KeyError, ET.ParseError) as exc:
            raise DocumentParseError("Invalid DOCX file") from exc
        try:
            root = ET.fromstring(document_xml)
        except ET.ParseError as exc:
            raise DocumentParseError("Malformed DOCX document XML") from exc

        def paragraph_text(p: ET.Element) -> str:
            return _with_notes("".join(t.text or "" for t in p.iter(f"{{{_W}}}t")), p, notes)

        body = root.find(f"{{{_W}}}body")
        out: list[tuple[ElementType, int | None, str]] = []
        if body is None:
            return out
        for child in list(body):
            tag = child.tag.split("}")[-1]
            if tag == "p":
                style = None
                ppr = child.find(f"{{{_W}}}pPr")
                if ppr is not None:
                    pstyle = ppr.find(f"{{{_W}}}pStyle")
                    if pstyle is not None:
                        style = pstyle.get(f"{{{_W}}}val")
                text = paragraph_text(child)
                if not text:
                    continue
                el_type, level = _style_to_element(style)
                out.append((el_type, level, text))
            elif tag == "tbl":
                row_texts: list[str] = []
                for tr in child.findall(f"{{{_W}}}tr"):
                    cells = []
                    for tc in tr.findall(f"{{{_W}}}tc"):
                        cells.append("\n".join(paragraph_text(p) for p in tc.iter(f"{{{_W}}}p")))
                    row_texts.append(" | ".join(cells))
                text = "\n".join(r for r in row_texts if r.strip())
                if text:
                    out.append((ElementType.TABLE, None, text))
        return out

    def _build(
        self,
        source: DocumentSource,
        rows: list[tuple[ElementType, int | None, str]],
        *,
        extraction: dict[str, object] | None = None,
    ) -> ParsedDocument:
        extraction = extraction or self.extraction_signature()
        doc_id = source.document_id
        section_stack: list[tuple[int, str]] = []
        elements: list[ParsedElement] = []
        doc_title: str | None = None
        full_text: list[str] = []

        for ordinal, (el_type, level, text) in enumerate(rows):
            full_text.append(text)
            if el_type in (ElementType.HEADING, ElementType.TITLE):
                lvl = level or 1
                while section_stack and section_stack[-1][0] >= lvl:
                    section_stack.pop()
                section_stack.append((lvl, text))
                if doc_title is None and el_type == ElementType.TITLE:
                    doc_title = text
            path = tuple(h for _lvl, h in section_stack)
            elements.append(
                ParsedElement(
                    element_id=f"{doc_id}#e{ordinal}",
                    ordinal=ordinal,
                    element_type=el_type,
                    text=text,
                    page_number=1,
                    section=path[-1] if path else None,
                    section_path=path,
                    metadata={"heading_level": level} if level is not None else {},
                )
            )

        title = str(source.metadata.get("title") or "") or doc_title or _stem(source.filename)
        page = ParsedPage(
            page_number=1,
            elements=tuple(elements),
            title=doc_title or title,
            page_type=PageType.NARRATIVE,
            text="\n\n".join(full_text),
        )
        return ParsedDocument(
            document_id=doc_id,
            title=title,
            own_title=doc_title if doc_title and doc_title != title else None,
            source_type="docx",
            parser_name=self.name,
            parser_version=self.version,
            page_count=None,
            pages=(page,),
            metadata={
                "extraction_backend": extraction["backend"],
                "extraction_backend_version": extraction["backend_version"],
            },
        )


def _stem(filename: str) -> str:
    base = (filename or "document").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0] or base
