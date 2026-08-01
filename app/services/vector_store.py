from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from app.models.schemas import SourceChunk
from app.services.chunker import TextChunk


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class WorkspaceIndexNotFound(FileNotFoundError):
    pass


class DocumentIndexNotFound(FileNotFoundError):
    pass


class WorkspaceVectorStore:
    def __init__(self, index_root: Path) -> None:
        self.index_root = index_root
        self.index_root.mkdir(parents=True, exist_ok=True)

    def index_file(self, workspace_id: str) -> Path:
        return self.index_root / workspace_id / "index.json"

    def exists(self, workspace_id: str) -> bool:
        return self.index_file(workspace_id).exists()

    def new_index(self, workspace_id: str) -> dict:
        return {
            "workspace_id": workspace_id,
            "created_at": now_utc_iso(),
            "updated_at": now_utc_iso(),
            "documents": [],
            "chunks": [],
            "embeddings": [],
        }

    def load(self, workspace_id: str) -> dict:
        path = self.index_file(workspace_id)
        if not path.exists():
            raise WorkspaceIndexNotFound(f"Workspace not found: {workspace_id}")

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def load_by_document_id(self, document_id: str) -> dict:
        for path in self.index_root.glob("*/index.json"):
            with path.open("r", encoding="utf-8") as file:
                index = json.load(file)

            for document in index.get("documents", []):
                if document.get("document_id") == document_id:
                    return index

        raise DocumentIndexNotFound(f"Document not found: {document_id}")

    def save(self, index: dict) -> None:
        workspace_id = index["workspace_id"]
        index["updated_at"] = now_utc_iso()
        path = self.index_file(workspace_id)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(index, file, ensure_ascii=False, indent=2)

    def add_document_chunks(
        self,
        *,
        index: dict,
        document: dict,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk count and embedding count do not match.")

        index["documents"].append(document)
        index["chunks"].extend(asdict(chunk) for chunk in chunks)
        index["embeddings"].extend(embeddings)

    def get_document(self, *, index: dict, document_id: str | None) -> dict:
        documents = index.get("documents", [])
        if not documents:
            raise DocumentIndexNotFound("Workspace has no indexed documents.")

        if not document_id:
            return documents[-1]

        for document in documents:
            if document.get("document_id") == document_id:
                return document

        raise DocumentIndexNotFound(f"Document not found in workspace: {document_id}")

    def search(
        self,
        *,
        index: dict,
        query_embedding: list[float],
        top_k: int,
        document_id: str | None = None,
    ) -> list[SourceChunk]:
        chunks = index.get("chunks", [])
        embeddings = index.get("embeddings", [])

        scored: list[tuple[float, dict]] = []
        for chunk, embedding in zip(chunks, embeddings, strict=False):
            if document_id and chunk.get("document_id") != document_id:
                continue

            score = cosine_similarity(query_embedding, embedding)
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[SourceChunk] = []
        for score, chunk in scored[:top_k]:
            text = str(chunk.get("text", ""))
            results.append(
                SourceChunk(
                    chunk_id=chunk["chunk_id"],
                    document_id=chunk["document_id"],
                    filename=chunk["filename"],
                    page=chunk.get("page"),
                    score=round(score, 4),
                    text_preview=text[:280],
                )
            )

        return results


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)
