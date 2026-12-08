"""Plotly visualizations for GlassBox LLM."""

from __future__ import annotations

from html import escape

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA


def embedding_pca_figure(
    prompt_vectors: np.ndarray,
    prompt_tokens: list[str],
    vocabulary_vectors: np.ndarray,
) -> go.Figure:
    """Plot prompt vectors alongside a random vocabulary sample using PCA."""
    prompt_vectors = np.asarray(prompt_vectors, dtype=np.float32)
    vocabulary_vectors = np.asarray(vocabulary_vectors, dtype=np.float32)
    combined = np.concatenate([vocabulary_vectors, prompt_vectors], axis=0)
    if combined.shape[0] < 2:
        combined = np.concatenate(
            [combined, np.zeros((2 - combined.shape[0], combined.shape[1]))], axis=0
        )
    coordinates = PCA(n_components=2).fit_transform(combined)
    vocabulary_count = vocabulary_vectors.shape[0]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=coordinates[:vocabulary_count, 0],
            y=coordinates[:vocabulary_count, 1],
            mode="markers",
            name="Sampled vocabulary",
            marker={"color": "#a8b2c1", "size": 5, "opacity": 0.45},
            hovertemplate="Vocabulary sample<extra></extra>",
        )
    )
    if prompt_vectors.shape[0]:
        figure.add_trace(
            go.Scatter(
                x=coordinates[vocabulary_count:, 0],
                y=coordinates[vocabulary_count:, 1],
                mode="markers+text",
                name="Prompt tokens",
                text=prompt_tokens,
                textposition="top center",
                marker={"color": "#ef8354", "size": 11},
                hovertemplate="%{text}<extra>Prompt token</extra>",
            )
        )
    figure.update_layout(
        title="Prompt-token embeddings in a sampled vocabulary space",
        xaxis_title="Principal component 1",
        yaxis_title="Principal component 2",
        template="plotly_white",
        legend={"orientation": "h"},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def attention_heatmap_figure(
    attention: np.ndarray, tokens: list[str], layer: int, head: int
) -> go.Figure:
    matrix = np.asarray(attention, dtype=np.float32)
    labels = [token[:24] for token in tokens]
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale="Blues",
            colorbar={"title": "Attention"},
            hovertemplate="Query: %{y}<br>Key: %{x}<br>Weight: %{z:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Layer {layer} · Head {head + 1}",
        xaxis_title="Key token (what this position can read)",
        yaxis_title="Query token (current position)",
        yaxis={"autorange": "reversed"},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def hidden_state_pca_figure(
    hidden_states: np.ndarray, tokens: list[str], layer: int
) -> go.Figure:
    vectors = np.asarray(hidden_states, dtype=np.float32)
    if vectors.shape[0] < 2:
        vectors = np.concatenate(
            [vectors, np.zeros((2 - vectors.shape[0], vectors.shape[1]))], axis=0
        )
        labels = tokens + ["(padding point)"] * (2 - len(tokens))
    else:
        labels = tokens
    coordinates = PCA(n_components=2).fit_transform(vectors)
    figure = go.Figure(
        go.Scatter(
            x=coordinates[: len(labels), 0],
            y=coordinates[: len(labels), 1],
            mode="markers+text",
            text=labels,
            textposition="top center",
            marker={"color": "#3569a8", "size": 10},
            hovertemplate="%{text}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Token hidden states after layer {layer}",
        xaxis_title="Principal component 1",
        yaxis_title="Principal component 2",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def probability_bar_figure(predictions: list[dict[str, object]]) -> go.Figure:
    tokens = [str(item["token"]) for item in predictions]
    probabilities = [float(item["probability"]) for item in predictions]
    figure = go.Figure(
        go.Bar(
            x=probabilities,
            y=tokens,
            orientation="h",
            marker_color="#3569a8",
            text=[f"{value:.2%}" for value in probabilities],
            textposition="outside",
            hovertemplate="%{y}<br>Probability: %{x:.4%}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Most likely next tokens (raw softmax)",
        xaxis_title="Probability",
        yaxis={"autorange": "reversed"},
        xaxis={"tickformat": ".0%"},
        template="plotly_white",
        margin={"l": 20, "r": 55, "t": 55, "b": 20},
    )
    return figure


def sampling_comparison_figure(
    candidates: list[dict[str, object]],
) -> go.Figure:
    tokens = [str(item["token"]) for item in candidates]
    raw = [float(item["probability"]) for item in candidates]
    adjusted = [float(item["adjusted_probability"]) for item in candidates]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            name="Raw softmax (T=1)",
            x=raw,
            y=tokens,
            orientation="h",
            marker_color="#7b8da6",
            hovertemplate="%{y}<br>Raw probability: %{x:.4%}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            name="Adjusted stored candidates",
            x=adjusted,
            y=tokens,
            orientation="h",
            marker_color="#ef8354",
            hovertemplate="%{y}<br>Adjusted probability: %{x:.4%}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Raw and resampled next-token distributions",
        xaxis_title="Probability",
        yaxis={"autorange": "reversed"},
        xaxis={"tickformat": ".1%"},
        barmode="group",
        template="plotly_white",
        legend={"orientation": "h"},
        margin={"l": 20, "r": 30, "t": 65, "b": 20},
    )
    return figure


def entropy_figure(steps: list[dict[str, object]]) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=[int(step["step"]) for step in steps],
            y=[float(step["entropy"]) for step in steps],
            mode="lines+markers",
            line={"color": "#3569a8"},
            marker={"size": 7},
            customdata=[
                [str(step["token"]), float(step["probability"])] for step in steps
            ],
            hovertemplate=(
                "Step %{x}<br>Entropy: %{y:.3f} nats"
                "<br>Token: %{customdata[0]}"
                "<br>Token probability: %{customdata[1]:.3%}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Next-token uncertainty across generation",
        xaxis_title="Generated step",
        yaxis_title="Entropy (nats)",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def confidence_figure(steps: list[dict[str, object]]) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=[int(step["step"]) for step in steps],
            y=[float(step["probability"]) for step in steps],
            marker={
                "color": [float(step["probability"]) for step in steps],
                "colorscale": [[0, "#d94b4b"], [1, "#35a66f"]],
                "cmin": 0,
                "cmax": 1,
            },
            customdata=[
                [str(step["token"]), int(step["rank"])] for step in steps
            ],
            hovertemplate=(
                "Step %{x}<br>Token: %{customdata[0]}"
                "<br>Raw probability: %{y:.3%}"
                "<br>Rank: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Raw model probability of each generated token",
        xaxis_title="Generated step",
        yaxis_title="Probability (T=1)",
        yaxis={"tickformat": ".0%"},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def logit_lens_figure(
    logit_lens: dict[int, list[dict[str, object]]],
) -> go.Figure:
    layers = sorted(logit_lens)
    top_items = [logit_lens[layer][0] for layer in layers]
    figure = go.Figure(
        go.Scatter(
            x=layers,
            y=[float(item["probability"]) for item in top_items],
            text=[str(item["token"]) for item in top_items],
            customdata=[
                [int(item["token_id"]), float(item["logit"])] for item in top_items
            ],
            mode="lines+markers+text",
            textposition="top center",
            line={"color": "#3569a8"},
            marker={"size": 8},
            hovertemplate=(
                "Layer %{x}<br>Top token: %{text}"
                "<br>Token ID: %{customdata[0]}"
                "<br>Probability: %{y:.3%}"
                "<br>Logit: %{customdata[1]:.3f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Top prediction at each layer (logit lens)",
        xaxis_title="Hidden-state layer",
        yaxis_title="Top-token probability",
        yaxis={"tickformat": ".0%"},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def attention_heads_grid_figure(
    attentions: np.ndarray, layer: int
) -> go.Figure:
    matrices = np.asarray(attentions, dtype=np.float32)
    head_count = matrices.shape[0]
    columns = 4
    rows = (head_count + columns - 1) // columns
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[f"Head {head + 1}" for head in range(head_count)],
        horizontal_spacing=0.04,
        vertical_spacing=0.12,
    )
    for head, matrix in enumerate(matrices):
        row, column = divmod(head, columns)
        row_edges = np.linspace(
            0, matrix.shape[0], min(32, matrix.shape[0]) + 1, dtype=int
        )
        column_edges = np.linspace(
            0, matrix.shape[1], min(32, matrix.shape[1]) + 1, dtype=int
        )
        downsampled = np.array(
            [
                [
                    matrix[row_edges[i] : row_edges[i + 1],
                           column_edges[j] : column_edges[j + 1]].mean()
                    for j in range(len(column_edges) - 1)
                ]
                for i in range(len(row_edges) - 1)
            ],
            dtype=np.float32,
        )
        figure.add_trace(
            go.Heatmap(
                z=downsampled,
                colorscale="Blues",
                showscale=False,
                zmin=0,
                zmax=float(np.max(matrices)),
                hovertemplate=(
                    f"Head {head + 1}<br>Downsampled attention: "
                    "%{z:.4f}<extra></extra>"
                ),
            ),
            row=row + 1,
            col=column + 1,
        )
        figure.update_xaxes(showticklabels=False, row=row + 1, col=column + 1)
        figure.update_yaxes(
            showticklabels=False, autorange="reversed", row=row + 1, col=column + 1
        )
    figure.update_layout(
        title=f"All attention heads · Layer {layer}",
        height=rows * 190,
        template="plotly_white",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    return figure


def cosine_similarity_figure(
    similarities: np.ndarray, tokens: list[str]
) -> go.Figure:
    labels = [token[:18] for token in tokens]
    figure = go.Figure(
        go.Heatmap(
            z=np.asarray(similarities, dtype=np.float32),
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar={"title": "Cosine"},
            hovertemplate=(
                "Token A: %{y}<br>Token B: %{x}"
                "<br>Cosine similarity: %{z:.4f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Cosine similarity across prompt-token embeddings",
        xaxis_title="Prompt token",
        yaxis_title="Prompt token",
        yaxis={"autorange": "reversed"},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def prompt_cosine_similarities(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("Prompt embeddings must be a 2D array.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    return normalized @ normalized.T


def build_html_report(
    result: dict[str, object],
    figures: list[tuple[str, go.Figure]],
    branch_result: dict[str, object] | None = None,
) -> str:
    prompt = escape(str(result["prompt"]))
    response = escape(str(result["response"]))
    settings = result["settings"]
    settings_html = "".join(
        f"<li><strong>{escape(str(key))}:</strong> {escape(str(value))}</li>"
        for key, value in settings.items()
    )
    template_text = escape(str(result.get("model_context_text", "")))
    raw_tokens = result.get("raw_tokens", [])
    raw_token_ids = result.get("raw_token_ids", [])
    token_rows = "".join(
        "<tr>"
        f"<td>{index + 1}</td><td>{escape(str(token))}</td>"
        f"<td>{int(token_id)}</td></tr>"
        for index, (token, token_id) in enumerate(zip(raw_tokens, raw_token_ids))
    )
    def candidate_sections(session_steps: list[dict[str, object]]) -> str:
        sections = []
        for step in session_steps:
            candidate_rows = "".join(
                "<tr>"
                f"<td>{int(candidate['rank'])}</td>"
                f"<td>{escape(str(candidate['token']))}</td>"
                f"<td>{int(candidate['token_id'])}</td>"
                f"<td>{float(candidate['logit']):.5f}</td>"
                f"<td>{float(candidate['probability']):.5%}</td>"
                f"<td>{float(candidate['sampling_probability']):.5%}</td>"
                "</tr>"
                for candidate in step["candidates"]
            )
            sections.append(
                f"<details><summary>Step {int(step['step'])}: "
                f"{escape(str(step['token']))} · raw probability "
                f"{float(step['probability']):.3%}</summary>"
                "<table><thead><tr><th>Rank</th><th>Token</th><th>ID</th>"
                "<th>Logit</th><th>Raw probability</th>"
                "<th>Generation probability</th></tr></thead>"
                f"<tbody>{candidate_rows}</tbody></table></details>"
            )
        return "".join(sections)

    original_candidate_sections = candidate_sections(result["steps"])
    charts = []
    for index, (title, figure) in enumerate(figures):
        plot = figure.to_html(
            full_html=False,
            include_plotlyjs=True if index == 0 else False,
            config={"responsive": True},
        )
        charts.append(f"<section><h2>{escape(title)}</h2>{plot}</section>")
    branch_html = ""
    if branch_result is not None:
        branch_html = (
            "<section><h2>Branched response</h2>"
            f"<p>{escape(str(branch_result['response']))}</p>"
            "<h3>Branch candidates by generation step</h3>"
            f"{candidate_sections(branch_result['steps'])}</section>"
        )
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>GlassBox LLM session report</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#172033}}
table{{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}}
th,td{{border:1px solid #d5dbe5;padding:.4rem;text-align:left}}
th{{background:#eef2f8}}details{{margin:.7rem 0}}summary{{cursor:pointer;font-weight:600}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6fa;padding:1rem}}
</style></head>
<body><h1>GlassBox LLM session report</h1>
<section><h2>Prompt</h2><pre>{prompt}</pre><h2>Response</h2><pre>{response}</pre>
<h2>Settings</h2><ul>{settings_html}</ul>
<p>Embedding dimension: {int(result['embedding_dimension'])} ·
Layers: {int(result['num_layers'])} ·
Model input tokens: {int(result['model_context_length'])}</p></section>
{branch_html}
<section><h2>Raw prompt tokens</h2><table><thead><tr><th>Position</th>
<th>Token</th><th>ID</th></tr></thead><tbody>{token_rows}</tbody></table></section>
<section><h2>Chat-template input</h2><pre>{template_text}</pre></section>
{''.join(charts)}
<section><h2>Stored top candidates by generation step</h2>
{original_candidate_sections}</section></body></html>"""
