# LocalGPT / GlassBox LLM

LocalGPT is a local Streamlit assistant built on
`Qwen/Qwen2.5-1.5B-Instruct`. It includes persistent chats, manual
KV-cache streaming, document RAG, and bounded GlassBox X-Ray trace analysis.

## Setup

```powershell
cd "D:\LLMAcadamia\GlassBox LLM"
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The Qwen model is about 3 GB and is downloaded/cached on first use.
`all-MiniLM-L6-v2` is about 90 MB. No external LLM API is used.
The app loads Qwen when the Streamlit application starts; subsequent reruns
reuse the cached model resource instead of loading it again.
Streaming output is rendered inside an assistant chat container, and the
saved assistant transcript is refreshed once after generation completes.

## Run and verify

```powershell
python -m py_compile app.py model.py tokenizer.py database.py chat.py memory.py document_loader.py embeddings.py rag.py vector_store.py xray.py visualization.py
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.headless=true --server.port=8501
python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('app.py').run(); print([str(e.value) for e in at.exception])"
```

## Features

- SQLite conversations and per-chat settings/system prompts
- Sidebar Today/Earlier grouping, open, rename, delete, and documents
- Local PDF/TXT/DOCX loading and per-chat persistent FAISS
- Page-aware PDF chunks and source metadata
- Context rewriting for vague follow-up retrieval queries
- Markdown chat, copy fallback, edit/regenerate controls
- Bounded X-Ray trace capture and lazy one-forward-pass analysis
- Copy control uses a small JavaScript component plus visible copy text

## RAG

PDF text keeps page numbers. TXT/DOCX use section/chunk metadata. The vector
index and metadata persist under `data/rag/<chat>/`. Upload dedupe uses a SHA
256 checksum. Document deletion removes vectors and rebuilds the in-memory
index. Scanned/empty PDFs display a no-text warning.

The RAG prompt requires answers to use only supplied context and to say when
the answer is not present.

## Verification fixes

- **Stop:** an assistant placeholder is persisted before streaming and
  checkpointed during generation. The sidebar Stop action persists the shared
  partial buffer and clears pending/generating state.
- **Edit:** database edit branching deletes the edited turn and every later
  turn before inserting the edited prompt and regenerating.
- **RAG:** short documents that fit the context budget are included in full;
  longer documents use embedding + BM25 reciprocal-rank fusion. The RAG prompt
  puts document context first and requires a quoted, grounded answer.

## X-Ray

Enable X-Ray in Settings to store prompt text and bounded candidates for an
assistant turn. Opening X-Ray and selecting Analyze runs one eager forward pass
over bounded prompt/generated token IDs. Available views include tokens,
embeddings, layers/norms, attention, hidden states, logits, and generation
entropy. Attention is causal and lower-triangular. Long prompts are capped
(default 256) and truncated sequences are announced.

## Verification status

The real Qwen model was available locally and completed short streaming and
RAG prompts in this environment. A three-page PDF was created for
verification; extraction and retrieval correctly returned page 2 for a plant
location question and the store reloaded across a fresh process.

Full browser interaction for every control may differ by Streamlit/runtime
state. Stop, Edit and Regenerate depend on Streamlit script cancellation/re-run
behavior and should be exercised interactively. The full PDF generation and
answer-quality result depends on model hardware/download state.

## Known limitations

- Streamlit cannot pause a blocking Python loop via a normal in-process button
  with absolute cross-browser guarantees. Stop is implemented through script
  cancellation/re-run and partial-answer persistence may depend on Streamlit
  re-run exception behavior.
- Full multi-turn/UI/browser automation was not fully certified in this pass.
- X-Ray "this turn's user message" uses user token IDs rather than a separate
  chat-templated forward pass; full prompt and generated IDs are used for the
  full-prompt view.
- The PDF in the original project request was not supplied; the verification
  PDF was generated locally.
