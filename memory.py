"""Short-term conversation memory and configurable token trimming."""

from __future__ import annotations

from typing import Any


def trim_history(messages: list[dict[str, str]], tokenizer: Any,
                 token_budget: int = 4096, reserve_tokens: int = 512) -> list[dict[str, str]]:
    """Keep the latest turns while respecting a configurable token budget."""
    if token_budget <= reserve_tokens:
        token_budget = reserve_tokens + 1
    available = token_budget - reserve_tokens
    kept: list[dict[str, str]] = []
    if messages:
        kept = [messages[-1]]
        text = "\n".join(f"{item['role']}: {item['content']}" for item in kept)
        if len(tokenizer.encode(text, add_special_tokens=False)) > available:
            return kept
    for message in reversed(messages[:-1]):
        candidate = [message, *kept]
        text = "\n".join(f"{item['role']}: {item['content']}" for item in candidate)
        count = len(tokenizer.encode(text, add_special_tokens=False))
        if count > available:
            break
        kept = candidate
    return kept
