from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import Settings, get_settings
from app.models.schemas import AskRequest, AskResponse, DocumentProfile, UploadResponse
from app.services.chunker import chunk_document
from app.services.document_loader import UnsupportedDocumentError, extract_document_text
from app.services.ollama_client import OllamaClient, OllamaServiceError
from app.services.vector_store import (
    DocumentIndexNotFound,
    WorkspaceIndexNotFound,
    WorkspaceVectorStore,
)
from app.services.workspace import create_document_id, create_workspace_id, sanitize_filename


router = APIRouter(prefix="/document", tags=["Document Intelligence"])
logger = logging.getLogger("sovra.document.routes")


def get_vector_store(settings: Settings) -> WorkspaceVectorStore:
    return WorkspaceVectorStore(settings.index_path)


def get_ollama_client(settings: Settings) -> OllamaClient:
    return OllamaClient(
        base_url=settings.ollama_base_url,
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        temperature=settings.llm_temperature,
        num_predict=settings.llm_num_predict,
        num_ctx=settings.llm_num_ctx,
        analysis_prompt_template_path=settings.analysis_prompt_template_path,
        qa_prompt_template_path=settings.qa_prompt_template_path,
        think=settings.ollama_think,
        debug_llm=settings.debug_llm,
        log_preview_chars=settings.llm_log_preview_chars,
        analysis_context_chars=settings.analysis_context_chars,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: str | None = Form(None),
) -> UploadResponse:
    settings = get_settings()
    vector_store = get_vector_store(settings)
    ollama = get_ollama_client(settings)

    filename = sanitize_filename(file.filename or "uploaded-document")
    suffix = Path(filename).suffix.lower()

    if suffix not in settings.allowed_extension_set:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {suffix}. Allowed: {settings.allowed_extensions}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail=f"Uploaded file is empty: {filename}")

    if len(content) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{filename} exceeds max size {settings.max_file_size_mb} MB.",
        )

    workspace_id = _clean_optional_string(workspace_id) or create_workspace_id()
    document_id = create_document_id()
    index = (
        vector_store.load(workspace_id)
        if vector_store.exists(workspace_id)
        else vector_store.new_index(workspace_id)
    )

    try:
        loaded_document = extract_document_text(filename, content)
    except UnsupportedDocumentError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract text from {filename}: {exc}",
        ) from exc

    if not loaded_document.text.strip():
        raise HTTPException(status_code=422, detail=f"No readable text found in {filename}.")

    chunks = chunk_document(
        loaded_document=loaded_document,
        workspace_id=workspace_id,
        document_id=document_id,
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail=f"No readable chunks found in {filename}.")

    if settings.debug_llm:
        logger.info(
            "[document.upload] workspace=%s document_id=%s filename=%s bytes=%s pages=%s words=%s chunks=%s",
            workspace_id,
            document_id,
            filename,
            len(content),
            loaded_document.page_count,
            loaded_document.word_count,
            len(chunks),
        )

    try:
        embeddings = await ollama.embed_texts([chunk.text for chunk in chunks])
        raw_profile = await ollama.analyze_document(loaded_document=loaded_document)
    except OllamaServiceError as exc:
        logger.warning(
            "[document.upload] llm_or_embedding_failed workspace=%s document_id=%s filename=%s error=%s",
            workspace_id,
            document_id,
            filename,
            exc,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        profile = _normalize_profile(raw_profile, filename=filename)
    except OllamaServiceError as exc:
        logger.warning(
            "[document.upload] profile_normalization_failed workspace=%s document_id=%s filename=%s error=%s raw_profile=%s",
            workspace_id,
            document_id,
            filename,
            exc,
            raw_profile,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    upload_path = settings.upload_path / workspace_id
    upload_path.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{document_id}_{filename}"
    (upload_path / stored_filename).write_bytes(content)

    profile_path = settings.profile_path / workspace_id
    profile_path.mkdir(parents=True, exist_ok=True)
    (profile_path / f"{document_id}.json").write_text(
        json.dumps(profile.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    document_record = {
        "document_id": document_id,
        "filename": filename,
        "stored_filename": stored_filename,
        "content_type": file.content_type or "application/octet-stream",
        "byte_size": len(content),
        "chunk_count": len(chunks),
        "pages": loaded_document.page_count,
        "word_count": loaded_document.word_count,
        "profile": profile.model_dump(),
    }
    vector_store.add_document_chunks(
        index=index,
        document=document_record,
        chunks=chunks,
        embeddings=embeddings,
    )
    vector_store.save(index)

    return UploadResponse(
        status="analyzed",
        workspace_id=workspace_id,
        document_id=document_id,
        filename=filename,
        content_type=document_record["content_type"],
        doc_type=profile.doc_type,
        label=profile.label,
        pages=loaded_document.page_count,
        word_count=loaded_document.word_count,
        summary=profile.summary,
        dates=profile.key_dates,
        parties=profile.parties,
        financial=profile.financials,
        obligations=profile.obligations,
        risks=profile.risks,
        key_clauses=profile.key_clauses,
        recommended_questions=profile.recommended_questions,
        total_chunks=len(index.get("chunks", [])),
    )


@router.post("/ask", response_model=AskResponse)
async def ask_document(payload: AskRequest) -> AskResponse:
    settings = get_settings()
    vector_store = get_vector_store(settings)
    ollama = get_ollama_client(settings)

    workspace_id = _clean_optional_string(payload.workspace_id)
    document_id = _clean_optional_string(payload.document_id)

    if settings.debug_llm:
        logger.info(
            "[document.ask] start workspace=%s document_id=%s question=%r",
            workspace_id,
            document_id,
            payload.question,
        )

    if not workspace_id and not document_id:
        raise HTTPException(
            status_code=400,
            detail="Upload a document first. The request needs workspace_id or document_id.",
        )

    try:
        index = (
            vector_store.load(workspace_id)
            if workspace_id
            else vector_store.load_by_document_id(document_id or "")
        )
        document = vector_store.get_document(index=index, document_id=document_id)
    except WorkspaceIndexNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentIndexNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    workspace_id = index["workspace_id"]
    document_id = str(document["document_id"])

    if settings.debug_llm:
        logger.info(
            "[document.ask] index_loaded workspace=%s document_id=%s documents=%s chunks=%s",
            workspace_id,
            document_id,
            len(index.get("documents", [])),
            len(index.get("chunks", [])),
        )

    try:
        query_embedding = await ollama.embed_query(payload.question)
    except OllamaServiceError as exc:
        logger.warning(
            "[document.ask] query_embedding_failed workspace=%s document_id=%s error=%s",
            workspace_id,
            document_id,
            exc,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    source_chunks = vector_store.search(
        index=index,
        query_embedding=query_embedding,
        top_k=settings.retrieval_top_k,
        document_id=document_id,
    )
    if not source_chunks:
        raise HTTPException(status_code=422, detail="Document has no retrievable chunks.")

    if settings.debug_llm:
        logger.info(
            "[document.retrieval] workspace=%s document_id=%s top_k=%s results=%s",
            workspace_id,
            document_id,
            settings.retrieval_top_k,
            [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "page": chunk.page,
                    "score": chunk.score,
                    "preview": chunk.text_preview[:180],
                }
                for chunk in source_chunks
            ],
        )

    chunk_text_by_id = {
        chunk["chunk_id"]: chunk["text"]
        for chunk in index.get("chunks", [])
    }
    document_profile = document.get("profile", {})

    try:
        llm_result = await ollama.answer_question(
            question=payload.question,
            document_profile=document_profile,
            source_chunks=source_chunks,
            chunk_text_by_id=chunk_text_by_id,
        )
    except OllamaServiceError as exc:
        logger.warning(
            "[document.ask] llm_failed workspace=%s document_id=%s question=%r error=%s",
            workspace_id,
            document_id,
            payload.question,
            exc,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    source = llm_result.get("source")
    if not isinstance(source, str) or not source.strip():
        source = ", ".join(sorted({chunk.filename for chunk in source_chunks}))

    steps = llm_result.get("steps")
    if not isinstance(steps, list):
        steps = []

    title = llm_result.get("title")
    if not isinstance(title, str) or not title.strip():
        title = "Document Answer"

    quote = llm_result.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        quote = None

    return AskResponse(
        title=title,
        answer=str(llm_result["answer"]).strip(),
        source=source,
        steps=[str(step) for step in steps],
        citations=source_chunks,
        quote=quote,
        workspace_id=workspace_id,
        document_id=document_id,
    )


def _normalize_profile(raw_profile: dict[str, Any], *, filename: str) -> DocumentProfile:
    label = _coerce_string(raw_profile.get("label")) or Path(filename).stem.replace("_", " ")
    summary = _coerce_string(raw_profile.get("summary"))
    if not summary:
        raise OllamaServiceError("LLM document analysis did not include a valid summary.")

    doc_type = (_coerce_string(raw_profile.get("doc_type")) or "other").lower()

    return DocumentProfile(
        doc_type=doc_type,
        label=label,
        summary=summary,
        parties=_coerce_string_list(raw_profile.get("parties")),
        key_dates=_coerce_string_list(raw_profile.get("key_dates")),
        financials=_coerce_string_list(raw_profile.get("financials")),
        obligations=_coerce_string_list(raw_profile.get("obligations")),
        risks=_coerce_string_list(raw_profile.get("risks")),
        key_clauses=_coerce_string_list(raw_profile.get("key_clauses")),
        recommended_questions=_coerce_string_list(raw_profile.get("recommended_questions")),
    )


def _coerce_string(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return str(value).strip()


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []

    if isinstance(value, list):
        rows = []
        for item in value:
            if isinstance(item, dict):
                cleaned = json.dumps(item, ensure_ascii=False)
            else:
                cleaned = str(item)

            cleaned = cleaned.strip()
            if cleaned:
                rows.append(cleaned)
        return rows

    cleaned = str(value).strip()
    return [cleaned] if cleaned else []


def _clean_optional_string(value: str | None) -> str | None:
    if value is None:
        return None

    cleaned = value.strip()
    return cleaned or None
