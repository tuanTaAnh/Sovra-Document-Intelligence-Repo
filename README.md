# Sovra Document Intelligence API

Module D backend for the Sovra AI Document Intelligence demo.

This service replaces the previous hard-coded Document demo with a document-driven flow:

1. Upload a PDF, DOCX, TXT, or MD file with `POST /document/upload`.
2. Extract readable text from the uploaded document.
3. Split extracted text into overlapping chunks.
4. Create embeddings for every chunk with Ollama.
5. Ask the LLM to produce a structured document profile.
6. Store the document profile, chunks, and vectors in a local workspace index.
7. Embed each user question.
8. Retrieve the most relevant chunks with cosine similarity.
9. Ask the LLM to answer using only the retrieved document context.

There is no keyword-based answer routing and no hard-coded document profile. If the uploaded document does not contain enough information, the prompt instructs the LLM to say so.

## Repository Scope

This repository contains only the Module D backend service.

Runtime uploads, generated indexes, generated profiles, local `.env` files, virtual environments, Python cache files, and logs are intentionally ignored by Git. The `storage` folder keeps only `.gitkeep` placeholders so Docker/local runs have stable directories without committing uploaded documents or generated indexes.

## Requirements

- Python 3.11+
- Ollama running locally
- Embedding model: `nomic-embed-text`
- LLM model: `qwen3:4b`

Pull the models once before running the API:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b
```

## Docker

For Docker on macOS, the compose file points Ollama to `http://host.docker.internal:11434`.

```bash
cd Sovra-Document-Intelligence-Repo
docker compose up --build
```

Health check:

```bash
curl http://127.0.0.1:8005/health
```

## API

Upload a document:

```bash
curl -X POST http://127.0.0.1:8005/document/upload \
  -F "file=@../Sovra-Software-Repo/public/samples/sovra-service-agreement-sample.txt"
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8005/document/ask \
  -H "Content-Type: application/json" \
  -d '{"workspace_id":"<workspace_id_from_upload>","document_id":"<document_id_from_upload>","question":"What does the liability clause say?"}'
```

## Frontend Connection

The React frontend should use:

```text
VITE_DOCUMENT_API_BASE_URL=http://127.0.0.1:8005
```

Other legacy demos can keep using:

```text
VITE_DEMO_API_BASE_URL=http://127.0.0.1:8003
```

## Debug Logs

Local Docker Compose enables detailed LLM debug logs by default:

```text
SOVRA_DOCUMENT_DEBUG_LLM=true
SOVRA_DOCUMENT_OLLAMA_THINK=false
```

The logs include request metadata, retrieved chunks, prompt size, and a preview of the raw LLM response when JSON parsing fails. Set debug logging to `false` when you do not want uploaded document or question content in container logs.

`SOVRA_DOCUMENT_OLLAMA_THINK=false` disables Qwen thinking output for the API call so the model returns the final JSON answer in the Ollama `response` field.

## Storage

Uploaded files are saved under `storage/uploads`.

Chunk metadata, document profiles, and vectors are saved under `storage/indexes/<workspace_id>/index.json`.

The current local vector store is intentionally simple for the demo. For a production multi-user deployment, replace `app/services/vector_store.py` with PostgreSQL + pgvector or another managed vector database.
