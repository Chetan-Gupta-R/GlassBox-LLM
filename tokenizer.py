"""Tokenization helpers for GlassBox LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paths import MODEL_CACHE_DIR

from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load_tokenizer(cache_dir: Path) -> Any:
    """Load the tokenizer from the same project-local Hugging Face cache."""
    if cache_dir.resolve() != MODEL_CACHE_DIR.resolve():
        raise ValueError(f"Tokenizer cache must remain inside this project: {MODEL_CACHE_DIR}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(cache_dir))


def tokenize_prompt(tokenizer: Any, prompt: str) -> tuple[list[int], list[str]]:
    """Return raw-prompt token IDs and readable token pieces."""
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(token_ids)
    return token_ids, [visible_token(piece) for piece in pieces]


def format_chat_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """Apply the model's instruction chat template and return its token IDs."""
    token_ids, _ = format_chat_prompt_details(tokenizer, prompt)
    return token_ids


def format_chat_prompt_details(
    tokenizer: Any, prompt: str
) -> tuple[list[int], str]:
    """Return chat-template token IDs and their exact rendered input text."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(formatted, "input_ids"):
        formatted = formatted.input_ids
    if hasattr(formatted, "tolist"):
        formatted = formatted.tolist()
    if formatted and isinstance(formatted[0], list):
        formatted = formatted[0]
    return [int(token_id) for token_id in formatted], rendered


def format_messages_prompt_details(
    tokenizer: Any, messages: list[dict[str, str]]
) -> tuple[list[int], str]:
    """Apply Qwen's template to a chat messages list."""
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(formatted, "input_ids"):
        formatted = formatted.input_ids
    if hasattr(formatted, "tolist"):
        formatted = formatted.tolist()
    if formatted and isinstance(formatted[0], list):
        formatted = formatted[0]
    return [int(token_id) for token_id in formatted], str(rendered)


def visible_token(token: str) -> str:
    """Render common tokenizer whitespace markers in a visible form."""
    return (
        token.replace("Ġ", "␠")
        .replace("▁", "␠")
        .replace("Ċ", "↵")
        .replace("\t", "⇥")
        .replace("\n", "↵")
        .replace("\r", "␍")
        .replace(" ", "␠")
    )
