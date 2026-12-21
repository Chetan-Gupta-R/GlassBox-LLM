"""Chunking and document-context construction for LocalGPT."""

from __future__ import annotations

import math
import re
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


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Small in-memory BM25-style keyword score for short structured documents."""
    query_terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 1]
    tokenized = [re.findall(r"[a-z0-9]+", text.lower()) for text in documents]
    average_length = sum(map(len, tokenized)) / max(1, len(tokenized))
    scores = [0.0] * len(documents)
    for term in set(query_terms):
        df = sum(term in tokens for tokens in tokenized)
        if not df:
            continue
        inverse_frequency = math.log(1 + (len(tokenized) - df + 0.5) / (df + 0.5))
        for index, tokens in enumerate(tokenized):
            frequency = tokens.count(term)
            if frequency:
                length_normalization = 1.0 - 0.75 + 0.75 * len(tokens) / max(1.0, average_length)
                scores[index] += inverse_frequency * (
                    frequency * 2.2 / (frequency + 1.2 * length_normalization)
                )
    return scores


def hybrid_rank(query: str, embedding_results: list[dict[str, Any]],
                metadata: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """Fuse embedding cosine ranking with keyword/BM25 ranking (RRF)."""
    keyword_scores = _bm25_scores(query, [item.get("text", "") for item in metadata])
    keyword_ranked = sorted(range(len(metadata)), key=lambda i: keyword_scores[i], reverse=True)
    keyword_rank = {index: rank for rank, index in enumerate(keyword_ranked)}
    fused: list[tuple[float, int, dict[str, Any]]] = []
    for index, item in enumerate(metadata):
        embedding_position = next(
            (rank for rank, result in enumerate(embedding_results)
             if result.get("text") == item.get("text") and result.get("page") == item.get("page")),
            len(metadata),
        )
        keyword_position = keyword_rank[index]
        score = 1.0 / (60 + embedding_position + 1) + 1.0 / (60 + keyword_position + 1)
        fused.append((score, index, item))
    fused.sort(key=lambda row: (row[0], row[1]), reverse=True)
    results = []
    for score, _, item in fused[:top_k]:
        result = dict(item)
        result["score"] = float(score)
        results.append(result)
    return results


def retrieval_context(store: Any, query: str, query_vector: Any,
                      top_k: int, token_budget: int = 4096) -> list[dict[str, Any]]:
    """Prefer full short documents, otherwise hybrid-ranked chunks."""
    metadata = store.metadata
    if not metadata:
        return []
    documents: dict[str, list[dict[str, Any]]] = {}
    for item in metadata:
        documents.setdefault(item.get("document", "Document"), []).append(item)
    estimated_chars = sum(len(item.get("text", "")) for item in metadata)
    if estimated_chars // 4 <= token_budget and len(documents) == 1:
        ordered = sorted(documents[next(iter(documents))],
                         key=lambda item: (item.get("page") or 0, item.get("chunk", 0)))
        return [dict(item) for item in ordered]
    embedding_results = store.search(query_vector, max(top_k * 3, top_k))
    return hybrid_rank(query, embedding_results, metadata, top_k)
