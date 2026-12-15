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
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from typing import Any
from zipfile import BadZipFile, ZipFile

from ..model import DocumentSource, ElementType, PageType, ParsedDocument, ParsedElement, ParsedPage
from ..parser import DocumentParseError
from ..structure import detect_source_type

PARSER_NAME = "native-docx"
PARSER_VERSION = "3"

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


_WQ = f"{{{_W}}}"
_WRAPPERS = {_WQ + tag for tag in ("hyperlink", "sdt", "sdtContent", "ins", "moveTo", "smartTag", "fldSimple")}
_DELETED_TABLE_PART = {_WQ + "tr": f"{_WQ}trPr/{_WQ}del", _WQ + "tc": f"{_WQ}tcPr/{_WQ}cellDel"}


def _deleted(node: ET.Element) -> bool:
    marker = _DELETED_TABLE_PART.get(node.tag)
    return marker is not None and node.find(marker) is not None


def _content(parent: ET.Element, *names: str, keep_grid: bool = False) -> Iterator[Any]:
    # Walk both python-docx typed XML nodes and ElementTree elements. A descendant search also enters deleted
    # revisions, drawings, text boxes and the properties of content controls.
    tags = {_WQ + name for name in names}
    stack = list(reversed(list(parent)))
    while stack:
        node = stack.pop()
        if not keep_grid and _deleted(node):
            continue
        if node.tag in tags:
            yield node
        elif node.tag in _WRAPPERS or (names == ("p",) and node.tag in {_WQ + "tbl", _WQ + "tr", _WQ + "tc"}):
            stack.extend(reversed(list(node)))


def _part(archive: ZipFile, kind: str) -> ET.Element:
    rels = "word/_rels/document.xml.rels"
    if rels in archive.namelist():
        for rel in ET.fromstring(archive.read(rels)):
            if rel.get("Type") != f"http://schemas.openxmlformats.org/officeDocument/2006/relationships/{kind}":
                continue
            if rel.get("TargetMode", "Internal") == "Internal":
                path = posixpath.normpath(posixpath.join("/word", rel.attrib["Target"])).lstrip("/")
                return ET.fromstring(archive.read(path))
    return ET.Element(kind)


def _value(node: ET.Element | None) -> str:
    return node.get(_WQ + "val", "") if node is not None else ""


def _on(node: ET.Element | None) -> bool:
    return node is not None and _value(node).lower() not in {"0", "false", "off"}


class _WordText:
    """One visible-text policy for paragraphs, cells and footnotes in both readers."""

    def __init__(self, archive: ZipFile):
        styles = _part(archive, "styles")
        self.styles = {s.get(_WQ + "styleId"): s for s in styles.findall(_WQ + "style")}
        self.defaults = {
            s.get(_WQ + "type"): key for key, s in self.styles.items() if s.get(_WQ + "default") in {"1", "true", "on"}
        }
        self.hidden = _on(styles.find(f"{_WQ}docDefaults/{_WQ}rPrDefault/{_WQ}rPr/{_WQ}vanish"))
        self.notes: dict[str, str] = {}
        for note in _part(archive, "footnotes").findall(_WQ + "footnote"):
            if note.get(_WQ + "type", "normal") == "normal":
                self.notes[note.attrib[_WQ + "id"]] = " ".join(
                    self.paragraph(p, in_note=True) for p in _content(note, "p")
                ).strip()

    def _hidden(self, style: ET.Element | None, kind: str, hidden: bool) -> bool:
        key = _value(style) or self.defaults.get(kind)
        seen = set()
        while key and key in self.styles:
            if key in seen:
                raise DocumentParseError("Cyclic DOCX style inheritance")
            seen.add(key)
            node = self.styles[key]
            # In styles vanish toggles visibility. A direct run setting is absolute.
            hidden ^= _on(node.find(f"{_WQ}rPr/{_WQ}vanish"))
            key = _value(node.find(_WQ + "basedOn"))
        return hidden

    def paragraph(self, p: ET.Element, *, in_note: bool = False) -> str:
        hidden = self._hidden(p.find(f"{_WQ}pPr/{_WQ}pStyle"), "paragraph", self.hidden)
        parts, notes = [], []
        for run in _content(p, "r"):
            direct = run.find(f"{_WQ}rPr/{_WQ}vanish")
            style = run.find(f"{_WQ}rPr/{_WQ}rStyle")
            run_hidden = _on(direct) if direct is not None else self._hidden(style, "character", hidden)
            if run_hidden:
                continue
            for node in run:
                if node.tag == _WQ + "t":
                    parts.append(node.text or "")
                elif node.tag == _WQ + "tab":
                    parts.append("\t")
                elif node.tag == _WQ + "cr" or (
                    node.tag == _WQ + "br" and node.get(_WQ + "type", "textWrapping") == "textWrapping"
                ):
                    parts.append("\n")
                elif node.tag == _WQ + "noBreakHyphen":
                    parts.append("-")
                elif not in_note and node.tag == _WQ + "footnoteReference":
                    key = node.get(_WQ + "id", "")
                    if key not in self.notes:
                        raise DocumentParseError("Unresolved DOCX footnote")
                    if self.notes[key]:
                        notes.append(f" [{self.notes[key]}]")
                        self.notes[key] = ""  # Bound repeated note amplification.
        return "".join(parts + notes).strip()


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
                reader = _WordText(archive)
        except (BadZipFile, KeyError, ET.ParseError) as exc:
            raise DocumentParseError("Invalid DOCX styles or footnotes") from exc
        document = docx.Document(BytesIO(data))
        body = document.element.body
        out: list[tuple[ElementType, int | None, str]] = []
        for child in _content(body, "p", "tbl"):
            tag = child.tag.split("}")[-1]
            if tag == "p":
                para = Paragraph(child, document)
                text = reader.paragraph(child)
                if not text:
                    continue
                style = para.style.name if para.style is not None else None
                el_type, level = _style_to_element(style)
                out.append((el_type, level, text))
            elif tag == "tbl":
                # Expose wrapped rows and cells directly to python-docx. Keep deleted grid positions
                # until after resolving merges, then suppress content originating in deleted rows.
                rows = list(_content(child, "tr", keep_grid=True))
                for row in rows:
                    row[:] = [*row.findall(_WQ + "trPr"), *_content(row, "tc", keep_grid=True)]
                child[:] = [*child.findall(_WQ + "tblPr"), *child.findall(_WQ + "tblGrid"), *rows]
                table = Table(child, document)
                rows_text = [
                    " | ".join(
                        ""
                        if _deleted(cell._tc.getparent())
                        else "\n".join(reader.paragraph(p) for p in _content(cell._tc, "p"))
                        for cell in row.cells
                        if not _deleted(cell._tc)
                    )
                    for row in table.rows
                    if not _deleted(row._tr)
                ]
                text = "\n".join(r for r in rows_text if r.strip())
                if text:
                    out.append((ElementType.TABLE, None, text))
        return out

    def _read_with_zip(self, data: bytes) -> list[tuple[ElementType, int | None, str]]:
        try:
            with ZipFile(BytesIO(data)) as archive:
                document_xml = archive.read("word/document.xml")
                reader = _WordText(archive)
        except (BadZipFile, KeyError, ET.ParseError) as exc:
            raise DocumentParseError("Invalid DOCX file") from exc
        try:
            root = ET.fromstring(document_xml)
        except ET.ParseError as exc:
            raise DocumentParseError("Malformed DOCX document XML") from exc

        body = root.find(f"{{{_W}}}body")
        out: list[tuple[ElementType, int | None, str]] = []
        if body is None:
            return out
        for child in _content(body, "p", "tbl"):
            tag = child.tag.split("}")[-1]
            if tag == "p":
                style = None
                ppr = child.find(f"{{{_W}}}pPr")
                if ppr is not None:
                    pstyle = ppr.find(f"{{{_W}}}pStyle")
                    if pstyle is not None:
                        style = pstyle.get(f"{{{_W}}}val")
                text = reader.paragraph(child)
                if not text:
                    continue
                el_type, level = _style_to_element(style)
                out.append((el_type, level, text))
            elif tag == "tbl":
                row_texts: list[str] = []
                for tr in _content(child, "tr"):
                    cells = []
                    for tc in _content(tr, "tc"):
                        cells.append("\n".join(reader.paragraph(p) for p in _content(tc, "p")))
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
