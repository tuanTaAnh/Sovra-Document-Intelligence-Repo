from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def create_workspace_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"docint-{timestamp}-{suffix}"


def create_document_id() -> str:
    return f"doc-{uuid.uuid4().hex[:12]}"


def sanitize_filename(filename: str) -> str:
    cleaned = Path(filename or "uploaded-document").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", cleaned).strip()
    cleaned = cleaned.replace(" ", "_")
    return cleaned or "uploaded-document"
