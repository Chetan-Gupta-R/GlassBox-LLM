from __future__ import annotations

from html import escape
from typing import Any
from uuid import uuid4

from paths import MODEL_CACHE_DIR

import numpy as np
import streamlit as st

from model import (
    MODEL_ID,
    adjust_stored_candidates,
    load_model,
    nearest_vocabulary_tokens,
    prompt_embeddings,
    run_branch_inference,
    run_inference,
    sample_vocabulary_embeddings,
)
from tokenizer import (
    format_chat_prompt_details,
    load_tokenizer,
    tokenize_prompt,
    visible_token,
)
from visualization import (
    attention_heatmap_figure,
    attention_heads_grid_figure,
    build_html_report,
    confidence_figure,
    cosine_similarity_figure,
    embedding_pca_figure,
    entropy_figure,
    hidden_state_pca_figure,
    logit_lens_figure,
    probability_bar_figure,
    prompt_cosine_similarities,
    sampling_comparison_figure,
)

MODEL_LAYER_COUNT = 28
MODEL_HEAD_COUNT = 12

st.set_page_config(page_title="GlassBox LLM", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading Qwen locally (first run downloads about 3 GB)...")
def get_model_resources() -> tuple[Any, Any, Any]:
    model, device = load_model(MODEL_CACHE_DIR)
    tokenizer = load_tokenizer(MODEL_CACHE_DIR)
    return model, tokenizer, device


def _confidence_color(probability: float) -> str:
    strength = float(
        np.clip((np.log10(max(probability, 1e-8)) + 4.0) / 3.7, 0.0, 1.0)
    )
    red = round(220 * (1.0 - strength) + 52 * strength)
    green = round(65 * (1.0 - strength) + 170 * strength)
    blue = round(60 * (1.0 - strength) + 90 * strength)
    return f"rgb({red},{green},{blue})"


def _render_confidence_text(steps: list[dict[str, Any]]) -> None:
    spans = []
    for step in steps:
        token_text = str(step["text"])
        if not token_text:
            continue
        token = escape(token_text)
        details = escape(
            f"Token: {token_text} | Raw probability: "
            f"{float(step['probability']):.3%} | Rank: {int(step['rank'])}",
            quote=True,
        )
        spans.append(
            f'<span title="{details}" style="background:{_confidence_color(float(step["probability"]))};'
            f'color:#fff;border-radius:3px;padding:1px 2px">{token}</span>'
        )
    st.markdown(
        '<div style="font-size:1.1rem;line-height:2;white-space:pre-wrap">'
        + "".join(spans)
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_tokens(result: dict[str, Any]) -> None:
    token_ids = result["raw_token_ids"]
    tokens = result["raw_tokens"]
    st.caption("Whitespace markers: ␠ space · ↵ newline · ⇥ tab")
    st.code(result["prompt"], language=None)
    st.metric("Raw prompt token count", len(token_ids))
    if token_ids:
        st.dataframe(
            [
                {"Position": index + 1, "Token": token, "Token ID": token_id}
                for index, (token, token_id) in enumerate(zip(tokens, token_ids))
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("This prompt contains no raw tokens.")

    with st.expander("Exact chat-template text sent to the model"):
        st.code(result["model_context_text"], language=None)
        st.caption(
            "The Tokens tab shows the raw text you entered. Generation instead "
            "uses this chat-templated text, including role markers and the "
            "assistant generation prefix."
        )
        if result["was_truncated"]:
            st.caption(
                "The displayed text is the actual truncated model context; the "
                "full template before truncation is shown below."
            )
            st.code(result["chat_template_text"], language=None)


def _render_embeddings(result: dict[str, Any]) -> None:
    vectors = np.asarray(result["prompt_embeddings"], dtype=np.float32)
    dimension = result["embedding_dimension"]
    st.metric("Embedding dimension", dimension)
    if vectors.shape[0] == 0:
        st.info("There are no prompt tokens to embed.")
        return

    stats = []
    for token, token_id, vector in zip(
        result["raw_tokens"], result["raw_token_ids"], vectors
    ):
        stats.append(
            {
                "Token": token,
                "Token ID": token_id,
                "Mean": float(np.mean(vector)),
                "Std": float(np.std(vector)),
                "Min": float(np.min(vector)),
                "Max": float(np.max(vector)),
                "L2 norm": float(np.linalg.norm(vector)),
            }
        )
    st.subheader("Per-token vector statistics")
    st.dataframe(stats, width="stretch", hide_index=True)

    token_index = st.selectbox(
        "Inspect a token embedding",
        range(len(result["raw_tokens"])),
        format_func=lambda index: (
            f"{index + 1}: {result['raw_tokens'][index]} "
            f"(ID {result['raw_token_ids'][index]})"
        ),
        key="embedding_token_index",
    )
    selected_vector = vectors[token_index]
    st.write("Vector values (first 32 dimensions):")
    st.code(np.array2string(selected_vector[:32], precision=5), language="text")
    with st.expander(f"Show all {dimension} vector values"):
        st.code(np.array2string(selected_vector, precision=6, max_line_width=120))

    st.subheader("Nearest vocabulary embeddings")
    selected_token_id = int(result["raw_token_ids"][token_index])
    neighbor_cache = st.session_state.setdefault("embedding_neighbor_cache", {})
    if selected_token_id not in neighbor_cache:
        model, tokenizer, _ = get_model_resources()
        neighbor_cache[selected_token_id] = nearest_vocabulary_tokens(
            model, tokenizer, selected_token_id
        )
    st.caption("Nearest tokens are ranked by cosine similarity to the selected token.")
    st.dataframe(
        neighbor_cache[selected_token_id],
        width="stretch",
        hide_index=True,
    )

    similarity_limit = 128
    similarity_count = min(len(result["raw_tokens"]), similarity_limit)
    similarities = prompt_cosine_similarities(vectors[:similarity_count])
    st.subheader("Prompt-token cosine similarities")
    if len(result["raw_tokens"]) > similarity_limit:
        st.caption(
            f"Showing the first {similarity_limit} prompt tokens to keep the "
            "similarity matrix readable."
        )
    st.plotly_chart(
        cosine_similarity_figure(
            similarities, result["raw_tokens"][:similarity_count]
        ),
        width="stretch",
        key="prompt_embedding_similarity",
    )

    st.subheader("2D PCA")
    st.caption(
        "PCA is fitted on a fixed random sample of vocabulary embeddings plus the "
        "prompt tokens, so short prompts still have useful context."
    )
    st.plotly_chart(
        embedding_pca_figure(
            vectors, result["raw_tokens"], result["vocabulary_embeddings"]
        ),
        width="stretch",
        key="embedding_pca",
    )


def _render_layers(result: dict[str, Any]) -> None:
    selected = st.selectbox(
        "Hidden-state layer",
        options=list(range(1, result["num_layers"] + 1)),
        index=min(27, result["num_layers"] - 1),
        format_func=lambda layer: f"Layer {layer}"
        + (" · quick pick" if layer in {1, 10, 20, 28} else ""),
        key="hidden_state_layer",
    )
    architecture = ["Input embeddings"]
    architecture.extend(
        f"{'▶ ' if layer == selected else '  '}Layer {layer}"
        for layer in range(1, result["num_layers"] + 1)
    )
    architecture.append("Output")
    st.code("\n  ↓\n".join(architecture), language=None)
    st.caption(
        "Each layer transforms the token representations. Select a layer to inspect "
        "its hidden state for every model-input token."
    )
    show_pca = st.checkbox("Visualize token states with PCA", value=True)
    hidden = np.asarray(result["hidden_states"][selected], dtype=np.float32)
    model_tokens = result["model_tokens"]
    if show_pca:
        st.plotly_chart(
            hidden_state_pca_figure(hidden, model_tokens, selected),
            width="stretch",
            key="hidden_state_pca",
        )
    else:
        st.dataframe(
            [
                {
                    "Token": token,
                    "Mean": float(np.mean(vector)),
                    "Std": float(np.std(vector)),
                    "Min": float(np.min(vector)),
                    "Max": float(np.max(vector)),
                    "L2 norm": float(np.linalg.norm(vector)),
                }
                for token, vector in zip(model_tokens, hidden)
            ],
            width="stretch",
            hide_index=True,
        )


def _set_attention_head(head: int) -> None:
    st.session_state["attention_head"] = head


def _render_attention(result: dict[str, Any]) -> None:
    layer = int(st.session_state["attention_layer"])
    head = int(st.session_state["attention_head"])
    scope = st.radio(
        "Attention sequence",
        ["Prompt only", "Prompt + response"],
        horizontal=True,
        key="attention_scope",
    )
    if scope == "Prompt + response":
        matrices_by_layer = result["full_attentions"]
        tokens = result["full_attention_tokens"]
        matrices = matrices_by_layer[layer]
        if result["full_attention_truncated"]:
            st.caption(
                f"The full sequence has {result['full_attention_length']} tokens. "
                f"Showing the final {len(tokens)} tokens; earlier query/key "
                "positions are omitted, so displayed row sums may be below 1."
            )
        else:
            st.caption("Rows include attention from both prompt and generated tokens.")
    else:
        matrices_by_layer = result["attentions"]
        tokens = result["model_tokens"]
        matrices = matrices_by_layer[layer]
        st.caption(
            "Prompt-only attention is causal: each token can read itself and earlier "
            "tokens, but not future tokens."
        )

    st.caption(
        "Rows are query tokens and columns are the tokens they read. "
        "The grid averages each head into a small thumbnail."
    )
    st.plotly_chart(
        attention_heads_grid_figure(matrices, layer),
        width="stretch",
        key="attention_heads_grid",
    )
    st.caption("Select a head thumbnail to load its full-resolution heatmap:")
    head_columns = st.columns(6)
    for head_index in range(matrices.shape[0]):
        with head_columns[head_index % len(head_columns)]:
            st.button(
                f"Head {head_index + 1}",
                key=f"pick_attention_head_{head_index}",
                type="primary" if head == head_index else "secondary",
                on_click=_set_attention_head,
                args=(head_index,),
            )
    attention = matrices[head]
    row_sums = np.asarray(attention, dtype=np.float32).sum(axis=1)
    st.caption(
        f"Layer {layer}, Head {head + 1} · displayed row sums range from "
        f"{row_sums.min():.3f} to {row_sums.max():.3f}."
    )
    st.plotly_chart(
        attention_heatmap_figure(attention, tokens, layer, head),
        width="stretch",
        key="attention_selected_heatmap",
    )


def _render_logits(result: dict[str, Any]) -> None:
    st.markdown("**Hidden state → LM head → Logits → Softmax → Probabilities**")
    st.caption(
        "The prompt's unfiltered, temperature-1 predictions are shown first. "
        "The logit lens applies the final norm and LM head to each layer's last-token "
        "hidden state."
    )
    st.plotly_chart(
        probability_bar_figure(result["first_step_predictions"]),
        width="stretch",
        key="prompt_next_token_probabilities",
    )
    st.dataframe(
        [
            {
                "Rank": rank,
                "Token": item["token"],
                "Token ID": item["token_id"],
                "Logit": item["logit"],
                "Probability": item["probability"],
            }
            for rank, item in enumerate(result["first_step_predictions"], start=1)
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Logit lens across layers")
    st.plotly_chart(
        logit_lens_figure(result["logit_lens"]),
        width="stretch",
        key="logit_lens_overview",
    )
    lens_layer = st.selectbox(
        "Inspect this layer's predicted tokens",
        options=list(result["logit_lens"]),
        index=len(result["logit_lens"]) - 1,
        key="logit_lens_layer",
    )
    lens_predictions = result["logit_lens"][lens_layer]
    st.caption(
        "At layer 28 this uses the same final norm and LM head as normal generation; "
        "its top prediction should match the prompt's actual next-token prediction."
    )
    st.plotly_chart(
        probability_bar_figure(lens_predictions),
        width="stretch",
        key="logit_lens_selected_layer",
    )

    st.subheader("Resample stored logits")
    st.caption(
        f"This preview re-applies sampling controls to the stored top "
        f"{result['settings']['stored_candidate_count']} candidates only. "
        "It does not rerun the model; adjusted probabilities are renormalized over "
        "those candidates."
    )
    selected_step = st.selectbox(
        "Generation step",
        options=range(1, len(result["steps"]) + 1),
        format_func=lambda step: (
            f"Step {step}: {result['steps'][step - 1]['token']}"
        ),
        key="resample_step",
    )
    control_columns = st.columns(3)
    with control_columns[0]:
        temperature = st.slider(
            "Preview temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(result["settings"]["temperature"]),
            step=0.05,
            key="resample_temperature",
        )
    with control_columns[1]:
        top_k = st.slider(
            "Preview Top-K (0 disables)",
            min_value=0,
            max_value=200,
            value=min(200, int(result["settings"]["top_k"])),
            key="resample_top_k",
        )
    with control_columns[2]:
        top_p = st.slider(
            "Preview Top-P",
            min_value=0.0,
            max_value=1.0,
            value=float(result["settings"]["top_p"]),
            step=0.05,
            key="resample_top_p",
        )
    candidates = adjust_stored_candidates(
        result["steps"][selected_step - 1]["candidates"],
        temperature,
        top_k,
        top_p,
    )
    st.plotly_chart(
        sampling_comparison_figure(candidates[:40]),
        width="stretch",
        key="stored_sampling_comparison",
    )
    st.caption("Chart shows the top 40 stored candidates; all 200 are used for filtering.")
    st.dataframe(
        [
            {
                "Rank": item["rank"],
                "Token": item["token"],
                "Token ID": item["token_id"],
                "Logit": item["logit"],
                "Raw softmax": item["probability"],
                "Adjusted (stored set)": item["adjusted_probability"],
            }
            for item in candidates[:40]
        ],
        width="stretch",
        hide_index=True,
    )


def _render_generation(result: dict[str, Any]) -> None:
    if not result["steps"]:
        st.info("No response tokens were generated.")
        return
    replay_step = st.slider(
        "Replay completed generation",
        min_value=1,
        max_value=len(result["steps"]),
        value=len(result["steps"]),
        key="generation_replay_step",
    )
    current = result["steps"][replay_step - 1]
    st.caption("Replay uses the completed trace; moving the slider does not rerun inference.")
    st.write(f"**Prompt:** {result['prompt']}")
    st.write(f"**Response after step {replay_step}:** {current['prefix']}")
    st.plotly_chart(
        probability_bar_figure(current["candidates"][:20]),
        width="stretch",
        key="generation_replay_probabilities",
    )
    st.dataframe(
        [
            {
                "Step": item["step"],
                "Generated token": item["token"],
                "Token ID": item["token_id"],
                "Raw probability": item["probability"],
                "Rank": item["rank"],
                "Entropy (nats)": item["entropy"],
                "Response so far": item["prefix"],
            }
            for item in result["steps"]
        ],
        width="stretch",
        hide_index=True,
    )
    st.subheader("Confidence by generated token")
    _render_confidence_text(result["steps"][:replay_step])
    st.plotly_chart(
        confidence_figure(result["steps"][:replay_step]),
        width="stretch",
        key="generation_confidence",
    )
    st.plotly_chart(
        entropy_figure(result["steps"][:replay_step]),
        width="stretch",
        key="generation_entropy",
    )


def _render_branch_controls(result: dict[str, Any]) -> None:
    if not result["steps"]:
        return
    st.subheader("What if another token were chosen?")
    step_number = st.selectbox(
        "Branch from generation step",
        options=range(1, len(result["steps"]) + 1),
        format_func=lambda step: f"Step {step}: {result['steps'][step - 1]['token']}",
        key="branch_step",
    )
    source_step = result["steps"][step_number - 1]
    candidates = source_step["candidates"]
    token_ids = [int(candidate["token_id"]) for candidate in candidates]
    original_id = int(source_step["token_id"])
    default_index = next(
        (index for index, candidate_id in enumerate(token_ids) if candidate_id != original_id),
        0,
    )
    selected_token_id = st.selectbox(
        "Alternative candidate token",
        options=token_ids,
        index=default_index,
        format_func=lambda candidate_id: next(
            (
                f"Rank {candidate['rank']}: {candidate['token']} "
                f"(raw p={candidate['probability']:.3%})"
                for candidate in candidates
                if candidate["token_id"] == candidate_id
            ),
            str(candidate_id),
        ),
        key=f"branch_candidate_{step_number}",
    )
    if st.button("Branch from this token", type="primary", key="create_branch"):
        model, tokenizer, device = get_model_resources()
        with st.spinner("Recomputing the continuation from the selected token..."):
            st.session_state["branch_result"] = run_branch_inference(
                model,
                tokenizer,
                result,
                step_number,
                int(selected_token_id),
                device,
            )


def _render_export(
    result: dict[str, Any], branch_result: dict[str, Any] | None
) -> None:
    report_key = (
        result["run_id"],
        branch_result["response"] if branch_result is not None else None,
    )
    if st.session_state.get("report_key") != report_key:
        layer = int(st.session_state["attention_layer"])
        head = int(st.session_state["attention_head"])
        figures = [
            ("Generated-token confidence", confidence_figure(result["steps"])),
            ("Generation entropy", entropy_figure(result["steps"])),
            ("Logit lens across layers", logit_lens_figure(result["logit_lens"])),
            (
                "Prompt attention",
                attention_heatmap_figure(
                    result["attentions"][layer][head],
                    result["model_tokens"],
                    layer,
                    head,
                ),
            ),
        ]
        st.session_state["report_html"] = build_html_report(
            result, figures, branch_result
        )
        st.session_state["report_key"] = report_key
    st.download_button(
        "Download standalone HTML report",
        data=st.session_state["report_html"],
        file_name="glassbox-llm-session.html",
        mime="text/html",
    )


st.title("GlassBox LLM")
st.caption(f"Local inference trace · {MODEL_ID}")

with st.spinner("Loading the local model into memory..."):
    model, tokenizer, device = get_model_resources()
st.caption(f"Model ready on {device}.")

with st.sidebar:
    st.header("Generation controls")
    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.05
    )
    top_k = st.slider("Top-K (0 disables)", min_value=0, max_value=100, value=40)
    top_p = st.slider("Top-P", min_value=0.05, max_value=1.0, value=0.9, step=0.05)
    max_new_tokens = st.slider(
        "Maximum new tokens", min_value=1, max_value=256, value=48, step=1
    )
    st.caption("Default is 48 tokens for quicker replies; raise it for longer answers.")
    st.divider()
    attention_layer = st.selectbox(
        "Attention layer",
        range(1, MODEL_LAYER_COUNT + 1),
        index=11,
        key="attention_layer",
    )
    attention_head = st.selectbox(
        "Attention head",
        range(MODEL_HEAD_COUNT),
        index=3,
        format_func=lambda head: f"Head {head + 1}",
        key="attention_head",
    )
    st.caption("The model and downloaded weights stay in this project folder.")

with st.form("generation_form"):
    prompt = st.text_area(
        "Enter your prompt",
        placeholder="What would you like to ask?",
        height=120,
    )
    generate = st.form_submit_button("Generate", type="primary")

if generate:
    if not prompt.strip():
        st.error("Enter a non-empty prompt before generating a response.")
    else:
        with st.spinner("Tracing the prompt and generating the response..."):
            raw_token_ids, raw_tokens = tokenize_prompt(tokenizer, prompt)
            chat_input_ids, chat_template_text = format_chat_prompt_details(
                tokenizer, prompt
            )
            result = run_inference(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                chat_input_ids=chat_input_ids,
                device=device,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
            result["raw_token_ids"] = raw_token_ids
            result["raw_tokens"] = raw_tokens
            result["model_tokens"] = [
                visible_token(tokenizer.convert_ids_to_tokens(token_id))
                for token_id in result["model_input_ids"]
            ]
            result["chat_template_text"] = chat_template_text
            result["model_context_text"] = (
                tokenizer.decode(
                    result["model_input_ids"],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                if result["was_truncated"]
                else chat_template_text
            )
            result["prompt_embeddings"] = prompt_embeddings(model, raw_token_ids)
            result["vocabulary_embeddings"] = sample_vocabulary_embeddings(model)
            result["device"] = str(device)
            result["run_id"] = uuid4().hex
            st.session_state["inference_result"] = result
            st.session_state.pop("branch_result", None)
            st.session_state.pop("embedding_neighbor_cache", None)
            st.session_state.pop("report_key", None)

if "inference_result" not in st.session_state:
    st.info("Enter a prompt and select **Generate** to inspect a local inference run.")
    st.stop()

result = st.session_state["inference_result"]
if result["was_truncated"]:
    st.warning(
        f"The formatted model input had {result['original_context_length']} tokens; "
        f"the first run is limited to the last {result['model_context_length']} "
        "tokens so attention and hidden-state views remain responsive."
    )

tabs = st.tabs(["Chat", "Tokens", "Embeddings", "Attention", "Layers", "Logits", "Generation"])
with tabs[0]:
    _render_branch_controls(result)
    branch_result = st.session_state.get("branch_result")
    if len(result["steps"]) >= result["settings"]["max_new_tokens"]:
        st.info(
            "The response reached its token limit. Increase Maximum new tokens "
            "in the sidebar if you want a longer answer."
        )
    if branch_result is None:
        st.subheader("Response")
        st.caption(
            f"Generated on {result['device']} with temperature "
            f"{result['settings']['temperature']}, Top-K {result['settings']['top_k']}, "
            f"Top-P {result['settings']['top_p']}."
        )
        st.write(f"**Prompt:** {result['prompt']}")
        _render_confidence_text(result["steps"])
    else:
        st.subheader("Original and branched responses")
        original_column, branch_column = st.columns(2)
        with original_column:
            st.markdown("**Original**")
            _render_confidence_text(result["steps"])
        with branch_column:
            st.markdown(
                f"**Branch from step {branch_result['branch_from_step']} · "
                f"token ID {branch_result['branch_token_id']}**"
            )
            _render_confidence_text(branch_result["steps"])
    if not result["response"]:
        st.info("The model generated no visible response text.")
    _render_export(result, branch_result)
with tabs[1]:
    st.subheader("Input → Tokens → Token IDs")
    _render_tokens(result)
with tabs[2]:
    st.subheader("Token IDs → Embedding vectors")
    _render_embeddings(result)
with tabs[3]:
    st.subheader("Causal self-attention")
    _render_attention(result)
with tabs[4]:
    st.subheader("Transformer layers and hidden states")
    _render_layers(result)
with tabs[5]:
    st.subheader("Next-token logits and probabilities")
    _render_logits(result)
with tabs[6]:
    st.subheader("Token-by-token generation")
    _render_generation(result)
