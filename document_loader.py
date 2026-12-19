"""Local document loading for PDF, TXT, and DOCX files."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_document(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        return [{"text": text, "page": None, "section": 1}] if text.strip() else []
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf is required to load PDF documents.") from exc
        pages = []
        for index, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "page": index, "section": index})
        return pages
    if suffix == ".docx":
        try:
            import docx
        except ImportError as exc:
            raise RuntimeError("python-docx is required to load DOCX documents.") from exc
        document = docx.Document(str(path))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return [{"text": text, "page": None, "section": 1}] if text.strip() else []
    raise ValueError(f"Unsupported document type: {suffix or '(none)'}")
