"""Chat prompt and context helpers."""

from __future__ import annotations

from typing import Any


def build_messages(system_prompt: str, history: list[dict[str, str]],
                   user_text: str, retrieved_context: str = "") -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt or "You are a helpful AI assistant."}]
    messages.extend(
        {"role": message["role"], "content": message["content"]}
        for message in history
        if message["role"] in {"user", "assistant"}
    )
    if retrieved_context:
        user_text = (
            "DOCUMENT CONTEXT (answer only from this text):\n"
            f"{retrieved_context}\n\n"
            "INSTRUCTIONS: Answer concisely and quote the relevant line when possible. "
            "If the answer is not in the document context, say exactly: "
            "\"The answer is not in the provided documents.\"\n\n"
            f"QUESTION: {user_text}"
        )
    messages.append({"role": "user", "content": user_text})
    return messages


def auto_title(text: str, limit: int = 48) -> str:
    title = " ".join(text.strip().split())
    if len(title) <= limit:
        return title or "New chat"
    return title[:limit].rsplit(" ", 1)[0].rstrip(" .,") + "..."
