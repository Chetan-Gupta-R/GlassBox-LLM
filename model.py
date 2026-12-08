"""Model loading and inference helpers for GlassBox LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paths import MODEL_CACHE_DIR

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen2 import modeling_qwen2

from tokenizer import MODEL_ID, visible_token

MAX_CONTEXT_TOKENS = 256
MAX_ATTENTION_TOKENS = 256
PREDICTION_COUNT = 20
STORED_CANDIDATE_COUNT = 200


def _stable_eager_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    key_states = modeling_qwen2.repeat_kv(key, module.num_key_value_groups)
    value_states = modeling_qwen2.repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(
        query.float(), key_states.float().transpose(2, 3)
    ) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nn.functional.dropout(
        weights, p=dropout, training=module.training
    )
    output = torch.matmul(weights, value_states.float()).to(query.dtype)
    return output.transpose(1, 2).contiguous(), weights.to(query.dtype)


def select_device() -> torch.device:
    """Choose the best available local inference device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dtype_for_device(device: torch.device) -> torch.dtype:
    """Use a device-compatible inference dtype."""
    if device.type in {"cuda", "mps"}:
        return torch.float16
    return torch.float32


def load_model(cache_dir: Path) -> tuple[Any, torch.device]:
    """Load the selected model, keeping every downloaded file in this project."""
    if cache_dir.resolve() != MODEL_CACHE_DIR.resolve():
        raise ValueError(f"Model cache must remain inside this project: {MODEL_CACHE_DIR}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = select_device()
    # FP16 query-key accumulation overflows for some Qwen attention heads.
    modeling_qwen2.eager_attention_forward = _stable_eager_attention_forward
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=str(cache_dir),
        dtype=dtype_for_device(device),
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    return model, device


def _filtered_distribution(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Apply temperature, top-K, and nucleus filtering to one logit vector."""
    scores = logits.float().clone()
    if temperature <= 0:
        probabilities = torch.zeros_like(scores)
        probabilities[torch.argmax(scores)] = 1.0
        return probabilities

    scores.div_(temperature)
    vocabulary_size = scores.numel()

    if 0 < top_k < vocabulary_size:
        kept_indices = torch.topk(scores, top_k).indices
        keep_mask = torch.zeros_like(scores, dtype=torch.bool)
        keep_mask[kept_indices] = True
        scores.masked_fill_(~keep_mask, float("-inf"))

    if top_p <= 0:
        best_index = torch.argmax(scores)
        scores.fill_(float("-inf"))
        scores[best_index] = logits.float()[best_index] / temperature
    elif top_p < 1:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        sorted_probabilities = torch.softmax(sorted_scores, dim=-1)
        cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
        remove_mask = cumulative_probabilities - sorted_probabilities >= top_p
        remove_mask[0] = False
        scores[sorted_indices[remove_mask]] = float("-inf")

    return torch.softmax(scores, dim=-1)


def adjust_stored_candidates(
    candidates: list[dict[str, Any]],
    temperature: float,
    top_k: int,
    top_p: float,
) -> list[dict[str, Any]]:
    """Re-filter the candidates recorded during generation without model execution."""
    if not candidates:
        return []
    logits = torch.tensor(
        [float(candidate["logit"]) for candidate in candidates],
        dtype=torch.float32,
    )
    probabilities = _filtered_distribution(logits, temperature, top_k, top_p)
    adjusted = probabilities.tolist()
    return [
        {**candidate, "adjusted_probability": adjusted[index]}
        for index, candidate in enumerate(candidates)
    ]


def _top_predictions(logits: torch.Tensor, tokenizer: Any) -> list[dict[str, Any]]:
    count = min(PREDICTION_COUNT, logits.numel())
    values, token_ids = torch.topk(logits.float(), count)
    probabilities = torch.softmax(logits.float(), dim=-1)[token_ids]
    return [
        {
            "token_id": int(token_id),
            "token": visible_token(tokenizer.convert_ids_to_tokens(int(token_id))),
            "logit": float(value),
            "probability": float(probability),
        }
        for value, token_id, probability in zip(
            values.tolist(), token_ids.tolist(), probabilities.tolist()
        )
    ]


def _top_candidates(
    logits: torch.Tensor,
    raw_probabilities: torch.Tensor,
    sampling_probabilities: torch.Tensor,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    count = min(STORED_CANDIDATE_COUNT, logits.numel())
    values, token_ids = torch.topk(logits.float(), count)
    token_id_list = token_ids.tolist()
    raw_probabilities = raw_probabilities[token_ids].tolist()
    sampling_probabilities = sampling_probabilities[token_ids].tolist()
    return [
        {
            "rank": rank,
            "token_id": int(token_id),
            "token": visible_token(tokenizer.convert_ids_to_tokens(int(token_id))),
            "logit": float(value),
            "probability": float(raw_probability),
            "sampling_probability": float(sampling_probability),
        }
        for rank, (value, token_id, raw_probability, sampling_probability) in enumerate(
            zip(
                values.tolist(),
                token_id_list,
                raw_probabilities,
                sampling_probabilities,
            ),
            start=1,
        )
    ]


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    return {
        token_id
        for token_id in (
            tokenizer.eos_token_id,
            model.config.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        )
        if isinstance(token_id, int) and token_id >= 0
    }


@torch.no_grad()
def _generate_from_cache(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    logits: torch.Tensor,
    past_key_values: Any,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_ids: set[int],
    prefix_ids: list[int] | None = None,
    first_step_number: int = 0,
) -> tuple[list[int], list[dict[str, Any]]]:
    generated_ids: list[int] = []
    steps: list[dict[str, Any]] = []
    decoded_prefix_ids = list(prefix_ids or [])

    for offset in range(max_new_tokens):
        raw_probabilities = torch.softmax(logits.float(), dim=-1)
        sampling_probabilities = _filtered_distribution(
            logits, temperature, top_k, top_p
        )
        if temperature <= 0:
            next_token = torch.argmax(sampling_probabilities)
        else:
            next_token = torch.multinomial(
                sampling_probabilities, num_samples=1
            ).squeeze(0)

        token_id = int(next_token.item())
        generated_ids.append(token_id)
        decoded_prefix_ids.append(token_id)
        token_logit = logits[token_id].float()
        token_text = tokenizer.decode(
            [token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        steps.append(
            {
                "step": first_step_number + offset + 1,
                "token_id": token_id,
                "token": visible_token(tokenizer.convert_ids_to_tokens(token_id)),
                "text": token_text,
                "probability": float(raw_probabilities[token_id]),
                "rank": int(torch.count_nonzero(logits.float() > token_logit).item()) + 1,
                "entropy": float(
                    -torch.sum(
                        raw_probabilities
                        * torch.log(raw_probabilities.clamp_min(1e-12))
                    ).item()
                ),
                "sampling_probability": float(sampling_probabilities[token_id]),
                "candidates": _top_candidates(
                    logits,
                    raw_probabilities,
                    sampling_probabilities,
                    tokenizer,
                ),
                "prefix": tokenizer.decode(
                    decoded_prefix_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ),
            }
        )

        if token_id in eos_ids or offset + 1 >= max_new_tokens:
            break

        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, 1), dtype=torch.long, device=device),
            ],
            dim=1,
        )
        output = model(
            input_ids=next_token.reshape(1, 1),
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        logits = output.logits[0, -1, :].float()
        past_key_values = output.past_key_values

    return generated_ids, steps


def _capture_full_attention(
    model: Any,
    tokenizer: Any,
    context_ids: list[int],
    generated_ids: list[int],
    device: torch.device,
) -> tuple[dict[int, np.ndarray], list[str], int]:
    full_ids = context_ids + generated_ids
    if not full_ids:
        return {}, [], 0

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            output_attentions=True,
            output_hidden_states=False,
            return_dict=True,
        )
    if output.attentions is None:
        raise RuntimeError("The model did not return full-sequence attention weights.")

    start = max(0, len(full_ids) - MAX_ATTENTION_TOKENS)
    attentions = {
        layer + 1: attention.squeeze(0)[:, start:, start:]
        .to(dtype=torch.float16, device="cpu")
        .numpy()
        for layer, attention in enumerate(output.attentions)
    }
    tokens = [
        visible_token(tokenizer.convert_ids_to_tokens(token_id))
        for token_id in full_ids[start:]
    ]
    return attentions, tokens, start


def run_inference(
    model: Any,
    tokenizer: Any,
    prompt: str,
    chat_input_ids: list[int],
    device: torch.device,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run a single prefill and manually decode tokens with a KV cache."""
    if not prompt.strip():
        raise ValueError("Enter a non-empty prompt before generating a response.")
    if not chat_input_ids:
        raise ValueError("The chat template produced no input tokens.")

    original_context_length = len(chat_input_ids)
    context_ids = chat_input_ids[-MAX_CONTEXT_TOKENS:]
    input_ids = torch.tensor([context_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        prefill = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=True,
            output_attentions=True,
            return_dict=True,
        )

        if prefill.attentions is None or prefill.hidden_states is None:
            raise RuntimeError(
                "The model did not return attention and hidden-state tensors. "
                "Confirm that eager attention is enabled."
            )

        hidden_states = {
            layer: prefill.hidden_states[layer]
            .squeeze(0)
            .to(dtype=torch.float16, device="cpu")
            .numpy()
            for layer in range(1, len(prefill.hidden_states))
        }
        attentions = {
            layer + 1: attention.squeeze(0)
            .to(dtype=torch.float16, device="cpu")
            .numpy()
            for layer, attention in enumerate(prefill.attentions)
        }

        current_logits = prefill.logits[0, -1, :].float()
        first_step_predictions = _top_predictions(current_logits, tokenizer)
        generated_ids, steps = _generate_from_cache(
            model=model,
            tokenizer=tokenizer,
            device=device,
            logits=current_logits,
            past_key_values=prefill.past_key_values,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_ids=_eos_token_ids(model, tokenizer),
        )

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    logit_lens: dict[int, list[dict[str, Any]]] = {}
    with torch.no_grad():
        layer_vectors = torch.stack(
            [hidden_state[0, -1] for hidden_state in prefill.hidden_states[1:]]
        )
        normalized_vectors = model.model.norm(layer_vectors)
        # The final captured state has already passed Qwen's final RMSNorm.
        normalized_vectors[-1] = layer_vectors[-1]
        lens_logits = model.lm_head(normalized_vectors).float()
        for layer, layer_logits in enumerate(lens_logits, start=1):
            logit_lens[layer] = _top_predictions(layer_logits, tokenizer)

    del prefill, layer_vectors, normalized_vectors, lens_logits, current_logits
    full_attentions, full_attention_tokens, full_attention_start = (
        _capture_full_attention(
            model, tokenizer, context_ids, generated_ids, device
        )
    )
    return {
        "prompt": prompt,
        "response": response,
        "steps": steps,
        "generated_ids": generated_ids,
        "model_input_ids": context_ids,
        "first_step_predictions": first_step_predictions,
        "logit_lens": logit_lens,
        "hidden_states": hidden_states,
        "attentions": attentions,
        "full_attentions": full_attentions,
        "full_attention_tokens": full_attention_tokens,
        "full_attention_start": full_attention_start,
        "full_attention_length": len(context_ids) + len(generated_ids),
        "full_attention_truncated": (
            len(context_ids) + len(generated_ids) > MAX_ATTENTION_TOKENS
        ),
        "was_truncated": original_context_length > len(context_ids),
        "original_context_length": original_context_length,
        "model_context_length": len(context_ids),
        "embedding_dimension": int(model.config.hidden_size),
        "num_layers": int(model.config.num_hidden_layers),
        "num_attention_heads": int(model.config.num_attention_heads),
        "settings": {
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "max_new_tokens": int(max_new_tokens),
            "stored_candidate_count": STORED_CANDIDATE_COUNT,
        },
    }


def run_branch_inference(
    model: Any,
    tokenizer: Any,
    original_result: dict[str, Any],
    step_number: int,
    candidate_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Replace one generated token and decode a continuation from that point."""
    if not 1 <= step_number <= len(original_result["steps"]):
        raise ValueError("Choose a generation step that exists in this result.")

    original_step = original_result["steps"][step_number - 1]
    candidate = next(
        (
            item
            for item in original_step["candidates"]
            if item["token_id"] == candidate_token_id
        ),
        None,
    )
    if candidate is None:
        raise ValueError("The selected token is not among the stored candidates.")

    prior_generated_ids = original_result["generated_ids"][: step_number - 1]
    branch_prefix_ids = prior_generated_ids + [candidate_token_id]
    model_input_ids = original_result["model_input_ids"] + branch_prefix_ids
    input_ids = torch.tensor([model_input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        prefill = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )

    prefix = tokenizer.decode(
        branch_prefix_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    selected_step = {
        **original_step,
        "token_id": candidate_token_id,
        "token": candidate["token"],
        "text": tokenizer.decode(
            [candidate_token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ),
        "probability": candidate["probability"],
        "rank": candidate["rank"],
        "sampling_probability": candidate["sampling_probability"],
        "prefix": prefix,
        "forced": True,
    }
    branch_steps = [
        *original_result["steps"][: step_number - 1],
        selected_step,
    ]
    remaining_tokens = max(
        0, original_result["settings"]["max_new_tokens"] - step_number
    )
    continuation_ids: list[int] = []
    continuation_steps: list[dict[str, Any]] = []
    if (
        remaining_tokens > 0
        and candidate_token_id not in _eos_token_ids(model, tokenizer)
    ):
        continuation_ids, continuation_steps = _generate_from_cache(
            model=model,
            tokenizer=tokenizer,
            device=device,
            logits=prefill.logits[0, -1, :].float(),
            past_key_values=prefill.past_key_values,
            attention_mask=attention_mask,
            max_new_tokens=remaining_tokens,
            temperature=original_result["settings"]["temperature"],
            top_k=original_result["settings"]["top_k"],
            top_p=original_result["settings"]["top_p"],
            eos_ids=_eos_token_ids(model, tokenizer),
            prefix_ids=branch_prefix_ids,
            first_step_number=step_number,
        )
    branch_steps.extend(continuation_steps)
    generated_ids = branch_prefix_ids + continuation_ids
    branch_result = {
        **original_result,
        "response": tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ),
        "steps": branch_steps,
        "generated_ids": generated_ids,
        "branch_from_step": step_number,
        "branch_token_id": candidate_token_id,
    }
    (
        branch_result["full_attentions"],
        branch_result["full_attention_tokens"],
        branch_result["full_attention_start"],
    ) = _capture_full_attention(
        model,
        tokenizer,
        original_result["model_input_ids"],
        generated_ids,
        device,
    )
    branch_result["full_attention_length"] = (
        len(original_result["model_input_ids"]) + len(generated_ids)
    )
    branch_result["full_attention_truncated"] = (
        branch_result["full_attention_length"] > MAX_ATTENTION_TOKENS
    )
    return branch_result


def prompt_embeddings(model: Any, token_ids: list[int]) -> np.ndarray:
    """Extract the learned input-token vectors for the raw prompt."""
    if not token_ids:
        return np.empty((0, int(model.config.hidden_size)), dtype=np.float32)
    device = next(model.parameters()).device
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    return embeddings.squeeze(0).float().cpu().numpy()


def sample_vocabulary_embeddings(
    model: Any, sample_size: int = 512, seed: int = 7
) -> np.ndarray:
    """Return a reproducible sample of the model's vocabulary vectors."""
    weights = model.get_input_embeddings().weight
    vocabulary_size = weights.shape[0]
    count = min(sample_size, vocabulary_size)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(vocabulary_size, generator=generator)[:count].to(
        weights.device
    )
    return weights[indices].detach().float().cpu().numpy()


def nearest_vocabulary_tokens(
    model: Any,
    tokenizer: Any,
    token_id: int,
    count: int = 10,
    chunk_size: int = 8192,
) -> list[dict[str, Any]]:
    """Find cosine-nearest vocabulary embeddings without copying the full table."""
    weights = model.get_input_embeddings().weight
    vocabulary_size = weights.shape[0]
    if not 0 <= token_id < vocabulary_size:
        raise ValueError(f"Token ID {token_id} is outside the vocabulary.")

    query = weights[token_id].detach().float()
    query_norm = torch.linalg.vector_norm(query).clamp_min(1e-12)
    best_scores = torch.empty(0, dtype=torch.float32, device=weights.device)
    best_ids = torch.empty(0, dtype=torch.long, device=weights.device)
    with torch.no_grad():
        for start in range(0, vocabulary_size, chunk_size):
            end = min(start + chunk_size, vocabulary_size)
            block = weights[start:end].detach().float()
            scores = torch.mv(block, query) / (
                torch.linalg.vector_norm(block, dim=1).clamp_min(1e-12)
                * query_norm
            )
            if start <= token_id < end:
                scores[token_id - start] = float("-inf")
            ids = torch.arange(start, end, dtype=torch.long, device=weights.device)
            merged_scores = torch.cat((best_scores, scores))
            merged_ids = torch.cat((best_ids, ids))
            keep_count = min(count, merged_scores.numel())
            best_scores, positions = torch.topk(merged_scores, keep_count)
            best_ids = merged_ids[positions]

    score_values = best_scores.cpu().tolist()
    id_values = best_ids.cpu().tolist()
    return [
        {
            "token_id": int(neighbor_id),
            "token": visible_token(
                tokenizer.convert_ids_to_tokens(int(neighbor_id))
            ),
            "similarity": float(score),
        }
        for neighbor_id, score in zip(id_values, score_values)
    ]
