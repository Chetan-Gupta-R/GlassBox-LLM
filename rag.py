"""Chunking and document-context construction for LocalGPT."""

from __future__ import annotations

from typing import Any


def chunk_pages(pages: list[dict[str, Any]], chunk_chars: int = 1000,
                overlap_chars: int = 150) -> list[dict[str, Any]]:
    chunks = []
    for page in pages:
        text = " ".join(page["text"].split())
        if not text:
            continue
        start = 0
        index = 0
        while start < len(text):
            end = min(len(text), start + chunk_chars)
            chunks.append({
                "text": text[start:end],
                "page": page.get("page"),
                "section": page.get("section"),
                "chunk": index,
                "document": "",
            })
            index += 1
            if end == len(text):
                break
            start = max(0, end - overlap_chars)
    return chunks


def format_context(results: list[dict[str, Any]]) -> str:
    parts = []
    for index, result in enumerate(results, start=1):
        location = f"page {result['page']}" if result.get("page") else f"section {result.get('section', 1)}"
        parts.append(f"[Source {index}: {result.get('document', 'Document')}, {location}]\n{result['text']}")
    return "\n\n".join(parts)


def rewrite_query(question: str, recent_messages: list[dict[str, str]]) -> str:
    """Add concise conversational context for vague follow-up questions."""
    question = question.strip()
    pronouns = {"it", "they", "this", "that", "those", "these", "he", "she"}
    if not question or not recent_messages:
        return question
    words = {word.lower().strip(".,!?;:") for word in question.split()}
    if not (words & pronouns) and len(question.split()) > 5:
        return question
    prior = [
        message["content"].strip()
        for message in reversed(recent_messages)
        if message["role"] in {"user", "assistant"} and message["content"].strip()
    ]
    for content in prior[:2]:
        if content:
            return f"{content[:300]} {question}"
    return question
