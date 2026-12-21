# GlassBox LLM

GlassBox LLM is a local, document-aware AI assistant built with Streamlit,
PyTorch, Transformers, SQLite, FAISS, and Sentence Transformers. It uses
`Qwen/Qwen2.5-1.5B-Instruct` locally and provides multi-turn chat, document
RAG, persistent conversations, and optional X-Ray inspection of model turns.

No external LLM API is used.

## Features

- Local Qwen chat with manual KV-cache streaming
- Persistent SQLite conversations and per-chat settings
- Chat sidebar with new/open/rename/delete actions and Today/Earlier grouping
- Persistent system prompts and generation settings
- Markdown responses, copy, regenerate, edit, and stop controls
- PDF, TXT, and DOCX upload
- Page-aware PDF sources and section/chunk sources for TXT/DOCX
- Per-chat FAISS indexes for document retrieval
- Short-document full-context retrieval and hybrid embedding/BM25 retrieval
- Optional GlassBox X-Ray traces and lazy analysis
- X-Ray tabs for tokens, embeddings, layers, attention, hidden states, logits,
  and generation/entropy

## Requirements

- Windows, Linux, or macOS
- Python 3.10 or newer
- Enough disk/memory for the local model and embedding model
- A CUDA GPU is optional; CPU and supported accelerators may be used

The Qwen model is approximately 3 GB. The default
`all-MiniLM-L6-v2` embedding model is approximately 90 MB and may be
downloaded on first use.

## Setup

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run GlassBox LLM:

```powershell
python -m streamlit run app.py
```

By default, Streamlit opens the app at `http://localhost:8501`.

The app loads the cached/model resource during application startup. A
subsequent Streamlit rerun reuses the cached resource.

## Usage

1. Start GlassBox LLM and wait for the model-loading status to finish.
2. Enter a prompt in the chat input.
3. Use the sidebar to change the system prompt and generation/retrieval settings.
4. Create and open chats using the sidebar.
5. Upload PDF, TXT, or DOCX files to attach documents to the active chat.
6. Enable **Use documents** to include retrieved document context.
7. Enable **LLM X-Ray traces** to store trace data for assistant turns.
8. Open an assistant message's X-Ray control, then select **Analyze** and
   inspect the available tabs.

## Project structure

- `app.py` - Streamlit application UI
- `model.py` - model loading, sampling, streaming, and X-Ray model helpers
- `tokenizer.py` - tokenizer and chat-template helpers
- `chat.py` - chat message and RAG prompt construction
- `memory.py` - context trimming and token-budget handling
- `database.py` - SQLite chats, messages, and document metadata
- `document_loader.py` - PDF, TXT, and DOCX extraction
- `embeddings.py` - Sentence Transformers embedding wrapper
- `vector_store.py` - persistent FAISS index and metadata
- `rag.py` - chunking, short-document/full-context selection, hybrid retrieval,
  and RAG context formatting
- `xray.py` - bounded trace/X-Ray forward-pass helpers
- `visualization.py` - Plotly visualization helpers
- `tests/` - unit tests
- `data/` - local SQLite database, uploaded documents, and RAG indexes

Runtime data under `data/` should generally remain local and is ignored by Git
as configured in `.gitignore`.

## RAG behavior

PDF text is extracted with page metadata. TXT and DOCX text uses section/chunk
metadata because those formats do not have reliable PDF-style page numbers.

For a short document that fits the configured context budget, GlassBox LLM
can include the complete document instead of relying only on top-k chunks.
For longer documents, retrieval combines embedding similarity with a simple
BM25-style keyword score using reciprocal-rank fusion.

The RAG prompt places document context before the question and asks the model
to answer only from that context. Out-of-context questions should be reported
as not present in the supplied documents.

Uploaded documents are deduplicated by checksum. Deleting a document removes
its metadata and vectors/index entries from the active chat.

## X-Ray

When enabled, X-Ray stores bounded prompt and next-token trace data for an
assistant turn. **Analyze** runs a lazy eager forward pass over stored/bounded
token IDs. Long prompts are capped to the configured maximum and the UI reports
when truncation occurred.

Available views:

- Tokens
- Embeddings
- Layers
- Attention
- Hidden States
- Logits
- Generation/entropy

Attention analysis is designed to remain causal/lower-triangular.

## Stop and message controls

- **Stop:** requests generation cancellation and clears pending/generation
  state. An assistant placeholder is persisted and partial output is
  checkpointed when possible.
- **Copy:** uses a small JavaScript clipboard component plus visible copyable
  text.
- **Regenerate:** generates another response for the associated turn.
- **Edit:** editing a user turn uses database branch semantics intended to remove
  the edited turn and later messages before regeneration.

Stop and edit behavior can depend on Streamlit rerun/cancellation timing and
should be verified interactively.

## Tests

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

Compile project modules:

```powershell
python -m py_compile app.py model.py tokenizer.py database.py chat.py memory.py document_loader.py embeddings.py rag.py vector_store.py xray.py visualization.py
```

Run Streamlit startup verification:

```powershell
python -m streamlit run app.py --server.headless=true --server.port=8501

python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('app.py').run(); print([str(e.value) for e in at.exception])"
```

## Current verification and known limitations

- The local Qwen model can be loaded and used for streaming in a supported
  environment.
- Unit tests cover chunking, metadata, context trimming, database CRUD,
  edit branching, query rewriting, retrieval ranking, and sampling cases.
- Human UI verification of every control is not fully automated and may vary
  with Streamlit/browser behavior.
- Stop partial persistence and edit truncation should be tested in live browser
  runs; cancellation behavior is timing-sensitive.
- RAG answer quality depends on document structure, retrieval, and the
  1.5B model. A full resume/multi-document before/after hit-rate evaluation
  should be run before claiming measured answer-quality improvements.
- X-Ray can be slow or memory-intensive for long prompts; sequence limits and
  lazy analysis are used to bound work.
- Model and embedding downloads require network access on first use unless
  already cached.

## Configuration and data

Data is stored locally under `data/`, including:

- `data/localgpt.sqlite3` - conversations, messages, settings, and documents
- `data/documents/<chat>/` - uploaded originals
- `data/rag/<chat>/` - FAISS index and metadata

These locations may contain personal/user documents and should not be
committed.

## License

Add an appropriate project license if this repository is intended for
distribution.
