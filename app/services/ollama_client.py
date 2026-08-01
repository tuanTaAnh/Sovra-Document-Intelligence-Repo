from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx

from app.models.schemas import SourceChunk
from app.services.document_loader import LoadedDocument


class OllamaServiceError(RuntimeError):
    pass


logger = logging.getLogger("sovra.document.ollama")


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str,
        embedding_model: str,
        llm_model: str,
        timeout_seconds: float,
        temperature: float,
        num_predict: int,
        num_ctx: int,
        analysis_prompt_template_path: str,
        qa_prompt_template_path: str,
        think: bool = False,
        debug_llm: bool = False,
        log_preview_chars: int = 4000,
        analysis_context_chars: int = 12000,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.analysis_prompt_template_path = Path(analysis_prompt_template_path)
        self.qa_prompt_template_path = Path(qa_prompt_template_path)
        self.think = think
        self.debug_llm = debug_llm
        self.log_preview_chars = log_preview_chars
        self.analysis_context_chars = analysis_context_chars

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception:
            return False

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for text in texts:
                embeddings.append(await self._embed_one(client, text))
        return embeddings

    async def embed_query(self, question: str) -> list[float]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await self._embed_one(client, question)

    async def _embed_one(self, client: httpx.AsyncClient, text: str) -> list[float]:
        payload = {
            "model": self.embedding_model,
            "prompt": text,
        }

        try:
            response = await client.post(f"{self.base_url}/api/embeddings", json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise OllamaServiceError("Ollama is not reachable for embeddings.") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaServiceError(
                f"Ollama embedding error: {exc.response.text[:300]}"
            ) from exc

        data = response.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise OllamaServiceError("Ollama did not return an embedding vector.")

        return [float(value) for value in embedding]

    async def analyze_document(self, *, loaded_document: LoadedDocument) -> dict[str, Any]:
        prompt = self._build_analysis_prompt(loaded_document=loaded_document)
        raw_text = await self._generate_json(prompt=prompt, operation="document_analysis")
        parsed = _parse_json_response(raw_text)

        summary = parsed.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise OllamaServiceError("LLM document analysis did not include a valid summary.")

        return parsed

    async def answer_question(
        self,
        *,
        question: str,
        document_profile: dict[str, Any],
        source_chunks: list[SourceChunk],
        chunk_text_by_id: dict[str, str],
    ) -> dict[str, Any]:
        prompt = self._build_qa_prompt(
            question=question,
            document_profile=document_profile,
            source_chunks=source_chunks,
            chunk_text_by_id=chunk_text_by_id,
        )
        raw_text = await self._generate_json(prompt=prompt, operation="document_qa")
        parsed = _parse_json_response(raw_text)

        answer = parsed.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise OllamaServiceError("LLM response did not include a valid answer.")

        return parsed

    async def _generate_json(self, *, prompt: str, operation: str) -> str:
        if self.debug_llm:
            logger.info(
                "[ollama.generate] operation=%s model=%s prompt_chars=%s temperature=%s num_predict=%s num_ctx=%s think=%s",
                operation,
                self.llm_model,
                len(prompt),
                self.temperature,
                self.num_predict,
                self.num_ctx,
                self.think,
            )

        payload = {
            "model": self.llm_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": self.think,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
        except httpx.ConnectError as exc:
            raise OllamaServiceError("Ollama is not reachable for LLM generation.") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaServiceError(
                f"Ollama generation error: {exc.response.text[:300]}"
            ) from exc

        data = response.json()
        raw_text = str(data.get("response", ""))
        if self.debug_llm:
            logger.info(
                "[ollama.generate] operation=%s response_metadata=%s",
                operation,
                _ollama_response_metadata(data, raw_text),
            )
            logger.info(
                "[ollama.generate] operation=%s raw_response_preview=%r",
                operation,
                _preview_text(raw_text, self.log_preview_chars),
            )

        if not raw_text.strip():
            if self.debug_llm:
                logger.warning(
                    "[ollama.generate] operation=%s empty_response metadata=%s",
                    operation,
                    _ollama_response_metadata(data, raw_text),
                )
            raise OllamaServiceError("Ollama returned empty generation response.")

        return raw_text

    def _build_analysis_prompt(self, *, loaded_document: LoadedDocument) -> str:
        template = self.analysis_prompt_template_path.read_text(encoding="utf-8")
        document_text = _analysis_excerpt(
            loaded_document.text,
            limit=self.analysis_context_chars,
        )

        return template.format(
            filename=loaded_document.filename,
            page_count=loaded_document.page_count,
            word_count=loaded_document.word_count,
            document_text=document_text,
        )

    def _build_qa_prompt(
        self,
        *,
        question: str,
        document_profile: dict[str, Any],
        source_chunks: list[SourceChunk],
        chunk_text_by_id: dict[str, str],
    ) -> str:
        template = self.qa_prompt_template_path.read_text(encoding="utf-8")
        context_blocks = []

        for chunk in source_chunks:
            page_label = f", page {chunk.page}" if chunk.page else ""
            context_blocks.append(
                "\n".join(
                    [
                        f"[source: {chunk.filename}{page_label}; chunk_id: {chunk.chunk_id}; score: {chunk.score}]",
                        chunk_text_by_id.get(chunk.chunk_id, chunk.text_preview),
                    ]
                )
            )

        return template.format(
            question=question,
            document_profile=json.dumps(document_profile, ensure_ascii=False, indent=2),
            context="\n\n---\n\n".join(context_blocks),
        )


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise OllamaServiceError("LLM returned invalid JSON.")
        parsed = json.loads(match.group())

    if not isinstance(parsed, dict):
        raise OllamaServiceError("LLM JSON response was not an object.")

    return parsed


def _analysis_excerpt(text: str, *, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text

    head_len = max(limit * 2 // 3, 1)
    tail_len = max(limit - head_len, 1)
    return f"{text[:head_len]}\n\n[... middle of document omitted for analysis prompt ...]\n\n{text[-tail_len:]}"


def _preview_text(text: str, limit: int) -> str:
    if limit <= 0:
        return ""

    if len(text) <= limit:
        return text

    return f"{text[:limit]}... [truncated {len(text) - limit} chars]"


def _ollama_response_metadata(data: dict[str, Any], raw_text: str) -> dict[str, Any]:
    metadata_keys = [
        "model",
        "created_at",
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ]
    metadata = {key: data.get(key) for key in metadata_keys if key in data}
    metadata["response_chars"] = len(raw_text)
    metadata["thinking_chars"] = len(str(data.get("thinking", "")))
    metadata["response_keys"] = sorted(data.keys())
    return metadata
