# GlassBox LLM

GlassBox LLM is a local Streamlit app that generates a response with
`Qwen/Qwen2.5-1.5B-Instruct` and visualizes the inference process.

## Setup

Use Python 3.10 or newer. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The requirements install the CUDA 12.8 PyTorch build for NVIDIA systems. The
app loads the model and tokenizer at startup, before a prompt can be submitted.
On the first start, it downloads them into `model_cache/` in this project
folder; expect approximately 3 GB of model download. No external LLM API is
used. On Apple Silicon or CPU-only systems, replace the PyTorch
requirement with the platform-appropriate build from the official PyTorch
installer; the app will select MPS or CPU when CUDA is unavailable.
The model uses half precision on accelerators, with attention calculations
accumulated in float32 for numerical stability.
Incremental decoding uses PyTorch's fused scaled-dot-product attention where
attention maps are not needed; eager attention remains enabled for the views
that display attention weights.

## Usage

Enter a prompt, adjust temperature, Top-K, Top-P, and maximum new tokens in the
sidebar, then select **Generate**. The default response limit is 48 tokens to
reduce wait time; the slider still allows up to 256. Inference is performed
once per generation click; the resulting trace is kept in Streamlit session
state while you change tabs or visualization controls. The app applies Qwen's
chat template for model input, while the Tokens and Embeddings tabs inspect the
raw prompt.

## Tabs

- **Chat** — Confidence-colored output and side-by-side what-if branches.
- **Tokens** — Raw prompt tokens and IDs, plus the exact chat-templated model
  input.
- **Embeddings** — Vector statistics and PCA, nearest vocabulary neighbors,
  and cosine similarity across prompt tokens.
- **Attention** — All-head thumbnails and a selected heatmap, with prompt-only
  or prompt-plus-response views.
- **Layers** — Transformer flow and selectable hidden-state PCA or statistics.
- **Logits** — Raw predictions, logit lens across layers, and resampling from
  stored top-200 candidates.
- **Generation** — Replay the completed token-by-token trace with confidence
  and entropy charts.

The Chat tab also offers a standalone HTML report download with embedded
interactive figures and per-step candidate tables.

## Sampling and attention notes

Temperature, Top-K, and Top-P previews operate on the stored top 200 logits for
each step; adjusted probabilities are renormalized over those candidates and
do not include lower-ranked vocabulary entries. Changing tabs or preview
controls does not rerun inference. Explicitly creating a what-if branch runs a
new continuation from the selected point.

When Top-K is enabled, nucleus sampling only sorts those Top-K scores, which is
equivalent to sorting the full vocabulary after Top-K masking and avoids
unnecessary sorting work.

Full-sequence attention is computed for prompt plus generated response. To
bound memory and chart size, the displayed full-sequence matrix is limited to
the final 256 tokens; if earlier keys are omitted, displayed row sums can be
below 1. Replay is the supported streaming fallback: it scrubs through a
completed generation rather than emitting tokens live.
