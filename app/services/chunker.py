from __future__ import annotations

from dataclasses import dataclass

from app.services.document_loader import LoadedDocument


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    workspace_id: str
    document_id: str
    filename: str
    page: int | None
    text: str


def chunk_document(
    *,
    loaded_document: LoadedDocument,
    workspace_id: str,
    document_id: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    chunk_number = 1

    for page in loaded_document.pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        for text in _split_text(
            page_text,
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        ):
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}-chunk-{chunk_number:04d}",
                    workspace_id=workspace_id,
                    document_id=document_id,
                    filename=loaded_document.filename,
                    page=page.page_number,
                    text=text,
                )
            )
            chunk_number += 1

    return chunks


def _split_text(
    text: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(
                _split_long_paragraph(
                    paragraph,
                    chunk_size_chars=chunk_size_chars,
                    chunk_overlap_chars=chunk_overlap_chars,
                )
            )
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())
            current = _overlap_tail(current, chunk_overlap_chars)
            current = f"{current}\n\n{paragraph}".strip() if current else paragraph
        else:
            current = paragraph

    if current:
        chunks.append(current.strip())

    return chunks


def _split_long_paragraph(
    text: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[str]:
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size_chars, text_length)
        chunks.append(text[start:end].strip())
        if end >= text_length:
            break
        start = max(end - chunk_overlap_chars, start + 1)

    return [chunk for chunk in chunks if chunk]


def _overlap_tail(text: str, chunk_overlap_chars: int) -> str:
    if chunk_overlap_chars <= 0:
        return ""

    tail = text[-chunk_overlap_chars:]
    first_space = tail.find(" ")
    if first_space > 0:
        return tail[first_space + 1 :].strip()

    return tail.strip()
