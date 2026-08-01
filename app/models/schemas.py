from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentProfile(BaseModel):
    doc_type: str = "other"
    label: str
    summary: str
    parties: list[str] = Field(default_factory=list)
    key_dates: list[str] = Field(default_factory=list)
    financials: list[str] = Field(default_factory=list)
    obligations: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    key_clauses: list[str] = Field(default_factory=list)
    recommended_questions: list[str] = Field(default_factory=list)


class IndexedDocument(BaseModel):
    document_id: str
    filename: str
    content_type: str
    byte_size: int
    status: Literal["indexed"]
    chunk_count: int
    pages: int
    word_count: int
    profile: DocumentProfile


class UploadResponse(BaseModel):
    status: Literal["analyzed"]
    workspace_id: str
    document_id: str
    filename: str
    content_type: str
    doc_type: str
    label: str
    pages: int
    word_count: int
    summary: str
    dates: list[str] = Field(default_factory=list)
    parties: list[str] = Field(default_factory=list)
    financial: list[str] = Field(default_factory=list)
    obligations: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    key_clauses: list[str] = Field(default_factory=list)
    recommended_questions: list[str] = Field(default_factory=list)
    total_chunks: int


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1)
    workspace_id: str | None = None
    document_id: str | None = None
    doc_type: str | None = None


class SourceChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None = None
    score: float
    text_preview: str


class AskResponse(BaseModel):
    title: str
    answer: str
    source: str
    steps: list[str] = Field(default_factory=list)
    citations: list[SourceChunk] = Field(default_factory=list)
    quote: str | None = None
    workspace_id: str
    document_id: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app: str
    version: str
    ollama: Literal["connected", "disconnected"]
    embedding_model: str
    llm_model: str
