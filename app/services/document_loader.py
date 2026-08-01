from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentPage:
    page_number: int | None
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    pages: list[DocumentPage]

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def word_count(self) -> int:
        return len(re.findall(r"\b\w+\b", self.text))


class UnsupportedDocumentError(ValueError):
    pass


def extract_document_text(filename: str, content: bytes) -> LoadedDocument:
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(filename, content)

    if suffix == ".docx":
        return _extract_docx(filename, content)

    if suffix in {".txt", ".md"}:
        return _extract_text(filename, content)

    raise UnsupportedDocumentError(f"Unsupported file type: {suffix or 'unknown'}")


def _extract_pdf(filename: str, content: bytes) -> LoadedDocument:
    reader = PdfReader(io.BytesIO(content))
    pages: list[DocumentPage] = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(DocumentPage(page_number=index, text=_normalize_text(text)))

    return LoadedDocument(filename=filename, pages=pages)


def _extract_docx(filename: str, content: bytes) -> LoadedDocument:
    document = Document(io.BytesIO(content))
    blocks: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            values = [
                cell.text.strip().replace("\n", " ")
                for cell in row.cells
                if cell.text.strip()
            ]
            if values:
                blocks.append(" | ".join(values))

    return LoadedDocument(
        filename=filename,
        pages=[DocumentPage(page_number=None, text=_normalize_text("\n\n".join(blocks)))],
    )


def _extract_text(filename: str, content: bytes) -> LoadedDocument:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("utf-8", errors="replace")

    return LoadedDocument(
        filename=filename,
        pages=[DocumentPage(page_number=None, text=_normalize_text(text))],
    )


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    normalized_lines: list[str] = []
    previous_blank = False

    for line in lines:
        is_blank = not line
        if is_blank and previous_blank:
            continue
        normalized_lines.append(line)
        previous_blank = is_blank

    return "\n".join(normalized_lines).strip()
