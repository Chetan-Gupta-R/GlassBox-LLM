"""Lightweight trace helpers for GlassBox X-Ray."""

from __future__ import annotations

from typing import Any


def compact_trace(steps: list[dict[str, Any]], top_n: int = 50) -> list[dict[str, Any]]:
    """Keep only bounded candidate lists for persistent chat traces."""
    compact = []
    for step in steps:
        item = dict(step)
        item["candidates"] = step.get("candidates", [])[:top_n]
        compact.append(item)
    return compact


def analyze_token_ids(model: Any, tokenizer: Any, token_ids: list[int],
                      device: Any, max_tokens: int = 256) -> dict[str, Any]:
    """Run one bounded eager forward pass for interactive X-Ray views."""
    import numpy as np
    import torch

    ids = [int(value) for value in token_ids]
    truncated = len(ids) > max_tokens
    ids = ids[-max_tokens:]
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(
            input_ids=input_tensor,
            attention_mask=torch.ones_like(input_tensor),
            output_attentions=True,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    attentions = [
        layer.squeeze(0).detach().float().cpu().numpy()
        for layer in (output.attentions or ())
    ]
    hidden_states = [
        state.squeeze(0).detach().float().cpu().numpy()
        for state in (output.hidden_states or ())
    ]
    embeddings = model.get_input_embeddings()(input_tensor).detach().float().cpu().numpy()[0]
    tokens = [visible_xray_token(tokenizer.convert_ids_to_tokens(token_id))
              for token_id in ids]
    logits = output.logits.detach().float().cpu().numpy()
    norms = [float(np.linalg.norm(state, axis=-1).mean()) for state in hidden_states]
    return {
        "token_ids": ids,
        "tokens": tokens,
        "truncated": truncated,
        "embeddings": embeddings,
        "attentions": attentions,
        "hidden_states": hidden_states,
        "hidden_norms": norms,
        "logits": logits,
    }


def visible_xray_token(token: str) -> str:
    if token is None:
        return ""
    return str(token).replace("Ġ", "␠").replace("▁", "␠").replace("Ċ", "↵")
