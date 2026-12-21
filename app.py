"""LocalGPT chat UI with persistent chats, RAG, and optional GlassBox X-Ray."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
try:
    from streamlit.runtime.scriptrunner import RerunException
except ImportError:
    RerunException = type("_RerunException", (BaseException,), {})

from chat import auto_title, build_messages
from database import Database
from document_loader import load_document
from embeddings import Embedder
from memory import trim_history
from model import load_model, stream_messages
from paths import MODEL_CACHE_DIR
from rag import chunk_pages, format_context, retrieval_context, rewrite_query
from tokenizer import load_tokenizer
from vector_store import VectorStore
from visualization import (
    attention_heatmap_figure,
    embedding_pca_figure,
    entropy_figure,
    hidden_state_pca_figure,
    probability_bar_figure,
)
from xray import analyze_token_ids

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
DB = Database(DATA / "localgpt.sqlite3")
DEFAULT_SYSTEM = "You are a helpful AI assistant. Explain concepts clearly with examples."

st.set_page_config(page_title="LocalGPT", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Loading Qwen locally...")
def resources():
    model, device = load_model(MODEL_CACHE_DIR)
    tokenizer = load_tokenizer(MODEL_CACHE_DIR)
    return model, tokenizer, device


@st.cache_resource
def embedder():
    return Embedder()


# Load once during application startup. Streamlit caches this resource, so later
# reruns and generations reuse the same model instead of triggering a reload.
startup_model, startup_tokenizer, startup_device = resources()


def now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def ensure_chat() -> str:
    active = st.session_state.get("active_chat")
    if active and DB.get_chat(active):
        return active
    chats = DB.list_chats()
    if chats:
        st.session_state.active_chat = chats[0]["id"]
        return chats[0]["id"]
    chat_id = str(uuid4())
    timestamp = now()
    DB.upsert_chat(chat_id, "New chat", DEFAULT_SYSTEM, defaults(), timestamp, timestamp)
    st.session_state.active_chat = chat_id
    return chat_id


def defaults() -> dict:
    return {"temperature": 0.7, "top_k": 50, "top_p": 0.9,
            "max_new_tokens": 512, "context_token_budget": 4096,
            "retrieval_top_k": 5}


def grouped_chats(chats: list[dict]) -> list[tuple[str, list[dict]]]:
    today = datetime.utcnow().date()
    groups = {"Today": [], "Earlier": []}
    for chat in chats:
        try:
            day = datetime.fromisoformat(chat["updated_at"].rstrip("Z")).date()
        except Exception:
            day = today
        groups["Today" if day == today else "Earlier"].append(chat)
    return [(name, items) for name, items in groups.items() if items]


def copy_control(text: str, key: str) -> None:
    safe = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
    components.html(
        f"""<button onclick="navigator.clipboard.writeText('{safe}')">Copy</button>
        <textarea style="width:100%;height:60px">{text}</textarea>""",
        height=95,
    )


def visible_xray(tokenizer, token_id: int) -> str:
    return str(tokenizer.convert_ids_to_tokens(token_id)).replace("Ġ", "␠").replace("▁", "␠")


active_id = ensure_chat()
chat = DB.get_chat(active_id)

with st.sidebar:
    st.title("LocalGPT")
    if st.button("+ New Chat", use_container_width=True):
        chat_id = str(uuid4())
        timestamp = now()
        DB.upsert_chat(chat_id, "New chat", DEFAULT_SYSTEM, defaults(), timestamp, timestamp)
        st.session_state.active_chat = chat_id
        st.rerun()

    for group, items in grouped_chats(DB.list_chats()):
        st.caption(group)
        for item in items:
            cols = st.columns([4, 1])
            if cols[0].button(item["title"], key=f"open-{item['id']}",
                               use_container_width=True):
                st.session_state.active_chat = item["id"]
                st.rerun()
            if cols[1].button("⋯", key=f"menu-{item['id']}", help="Rename/delete"):
                st.session_state[f"manage-{item['id']}"] = not st.session_state.get(
                    f"manage-{item['id']}", False
                )
            if st.session_state.get(f"manage-{item['id']}", False):
                title = st.text_input("Title", item["title"], key=f"title-{item['id']}")
                if st.button("Rename", key=f"rename-{item['id']}"):
                    DB.rename_chat(item["id"], title)
                    st.rerun()
                if st.button("Delete", key=f"delete-{item['id']}"):
                    DB.delete_chat(item["id"])
                    if st.session_state.active_chat == item["id"]:
                        st.session_state.active_chat = None
                    st.rerun()

    st.divider()
    st.subheader("Documents")
    for document in DB.list_documents(active_id):
        c1, c2 = st.columns([5, 1])
        c1.caption(document["name"])
        if c2.button("×", key=f"docdel-{document['id']}",
                     help=f"Delete {document['name']}"):
            store = VectorStore(DATA / "rag" / active_id)
            store.remove_document(document["name"])
            DB.delete_document(document["id"])
            try:
                Path(document["path"]).unlink(missing_ok=True)
            except OSError:
                pass
            st.rerun()

    st.divider()
    st.subheader("Settings")
    system_prompt = st.text_area("System prompt", chat["system_prompt"] or DEFAULT_SYSTEM,
                                 key=f"system-{active_id}")
    temperature = st.slider("Temperature", 0.0, 2.0,
                            float(chat["settings"].get("temperature", 0.7)))
    top_k = st.slider("Top-K", 0, 200, int(chat["settings"].get("top_k", 50)))
    top_p = st.slider("Top-P", 0.0, 1.0, float(chat["settings"].get("top_p", 0.9)))
    max_tokens = st.slider("Max new tokens", 32, 1024,
                           int(chat["settings"].get("max_new_tokens", 512)))
    retrieval_top_k = st.slider("Retrieval top-k", 1, 20,
                                int(chat["settings"].get("retrieval_top_k", 5)))
    context_budget = st.number_input("Context token budget", 512, 32768,
                                      int(chat["settings"].get("context_token_budget", 4096)))
    xray_enabled = st.toggle("Enable LLM X-Ray traces")
    if st.button("Stop generation", use_container_width=True):
        partial_id = st.session_state.get("assistant_partial_id")
        partial_text = st.session_state.get("assistant_partial_text", "")
        if partial_id:
            DB.update_message_full(int(partial_id), partial_text,
                                   {"partial": True})
        st.session_state["stop_requested"] = True
        st.session_state.pop("generating", None)
        st.session_state.pop("pending_prompt", None)
        st.rerun()
    if system_prompt != chat["system_prompt"]:
        DB.update_chat_system_prompt(active_id, system_prompt)

documents = DB.list_documents(active_id)
use_documents = st.toggle("Use documents", value=bool(documents),
                          disabled=not documents)

st.title(chat["title"])
messages = DB.get_messages(active_id)
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            c1, c2, c3 = st.columns([1, 1, 1])
            if c1.button("Copy", key=f"copy-{message['id']}"):
                copy_control(message["content"], f"copyjs-{message['id']}")
            if c2.button("Regenerate", key=f"regen-{message['id']}"):
                st.session_state["regenerate"] = message["id"]
                st.rerun()
            if c3.button("X-Ray", key=f"xray-{message['id']}"):
                st.session_state[f"xrayopen-{message['id']}"] = True
        if message["role"] == "user":
            if st.button("Edit", key=f"edit-{message['id']}"):
                st.session_state[f"editing-{message['id']}"] = True
            if st.session_state.get(f"editing-{message['id']}", False):
                edited = st.text_area("Edit message", message["content"],
                                      key=f"edittext-{message['id']}")
                if st.button("Save & regenerate", key=f"saveedit-{message['id']}"):
                    DB.edit_branch(active_id, message["id"], edited)
                    st.session_state[f"editing-{message['id']}"] = False
                    st.session_state["pending_prompt"] = edited
                    st.rerun()
        if message["sources"]:
            with st.expander("Sources"):
                for source in message["sources"]:
                    location = f"page {source['page']}" if source.get("page") else f"section {source.get('section', 1)}"
                    st.caption(f"{source.get('document', 'Document')} · {location} · score {source.get('score', 0):.3f}")
                    st.write(source["text"])
        if message["role"] == "assistant" and st.session_state.get(f"xrayopen-{message['id']}", False):
            trace = message["trace"] or {}
            if not trace:
                st.info("No X-Ray trace was captured for this turn.")
            else:
                scope = st.radio("Prompt scope", ["Full prompt", "This turn's user message"],
                                 key=f"scope-{message['id']}", horizontal=True)
                max_xray = st.slider("Maximum tokens", 32, 256, 256,
                                     key=f"xmax-{message['id']}")
                if st.button("Analyze", key=f"analyze-{message['id']}"):
                    try:
                        model, tokenizer, device = resources()
                        if scope == "This turn's user message":
                            ids = tokenizer.encode(prompt if False else
                                                   trace.get("user_prompt", ""),
                                                   add_special_tokens=False)
                        else:
                            ids = trace["model_input_ids"] + trace["generated_ids"]
                        analyzed = analyze_token_ids(model, tokenizer, ids, device, max_xray)
                        tabs = st.tabs(["Tokens", "Embeddings", "Layers", "Attention",
                                        "Hidden States", "Logits", "Generation"])
                        with tabs[0]:
                            st.code(trace["prompt"], language=None)
                            st.dataframe([{"Position": i + 1, "Token": t, "ID": tid}
                                          for i, (t, tid) in enumerate(zip(analyzed["tokens"], analyzed["token_ids"]))])
                        with tabs[1]:
                            vectors = np.asarray(analyzed["embeddings"])
                            st.dataframe([{"token": t, "mean": float(v.mean()),
                                           "std": float(v.std()), "norm": float(np.linalg.norm(v))}
                                          for t, v in zip(analyzed["tokens"], vectors)])
                            st.plotly_chart(embedding_pca_figure(
                                vectors, analyzed["tokens"],
                                np.zeros((min(512, vectors.shape[0]), vectors.shape[1]), dtype=np.float32)))
                        with tabs[2]:
                            st.write({"quick_picks": [1, 10, 20, 28], "norms": analyzed["hidden_norms"]})
                        with tabs[3]:
                            if analyzed["attentions"]:
                                layer = st.selectbox("Layer", range(1, len(analyzed["attentions"]) + 1),
                                                     key=f"al-{message['id']}") - 1
                                heads = analyzed["attentions"][layer].shape[0]
                                head = st.selectbox("Head", range(heads),
                                                    format_func=lambda i: f"Head {i + 1}",
                                                    key=f"ah-{message['id']}")
                                st.plotly_chart(attention_heatmap_figure(
                                    analyzed["attentions"][layer][head], analyzed["tokens"], layer + 1, head))
                        with tabs[4]:
                            if len(analyzed["hidden_states"]) > 1:
                                layer = st.selectbox("Hidden-state layer",
                                                     range(len(analyzed["hidden_states"])),
                                                     key=f"hl-{message['id']}")
                                st.plotly_chart(hidden_state_pca_figure(
                                    analyzed["hidden_states"][layer], analyzed["tokens"], layer))
                                st.write({"layer_norms": analyzed["hidden_norms"]})
                        with tabs[5]:
                            st.write("Final-position logits/softmax:")
                            logits = analyzed["logits"][-1, -1]
                            ids = np.argsort(logits)[-20:][::-1]
                            probs = np.exp(logits[ids] - logits[ids].max())
                            probs /= probs.sum()
                            st.plotly_chart(probability_bar_figure([
                                {"token": visible_xray(tokenizer, int(i)), "probability": float(p)}
                                for i, p in zip(ids, probs)
                            ]))
                        with tabs[6]:
                            st.plotly_chart(entropy_figure(trace["steps"]))
                        if analyzed["truncated"]:
                            st.warning("Sequence truncated to the configured maximum; X-Ray used the final tokens.")
                    except Exception as exc:
                        st.error(f"X-Ray analysis failed: {exc}")

uploaded = st.file_uploader("Attach PDF, TXT, or DOCX", type=["pdf", "txt", "docx"])
if uploaded is not None:
    doc_dir = DATA / "documents" / active_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    data = uploaded.getbuffer()
    checksum = hashlib.sha256(data).hexdigest()
    if DB.find_document_by_checksum(active_id, checksum):
        st.info("This document is already attached.")
    else:
        destination = doc_dir / uploaded.name
        destination.write_bytes(data)
        pages = load_document(destination)
        if pages:
            chunks = chunk_pages(pages)
            for chunk in chunks:
                chunk["document"] = uploaded.name
            vectors = embedder().encode([chunk["text"] for chunk in chunks])
            store = VectorStore(DATA / "rag" / active_id)
            store.add(vectors, chunks)
            DB.add_document(str(uuid4()), active_id, uploaded.name, str(destination),
                            checksum, {"pages": len(pages), "chunks": len(chunks)}, now())
            st.success(f"Indexed {uploaded.name}")
            st.rerun()
        else:
            st.warning("No text could be extracted from this PDF or document.")

regenerate_id = st.session_state.pop("regenerate", None)
if regenerate_id:
    all_messages = DB.get_messages(active_id)
    target = next((m for m in all_messages if m["id"] == regenerate_id), None)
    if target:
        target_index = all_messages.index(target)
        prior_user = next((m for m in reversed(all_messages[:target_index])
                           if m["role"] == "user"), None)
        if prior_user:
            DB.delete_message(regenerate_id)
            st.session_state["pending_prompt"] = prior_user["content"]
            st.rerun()

pending = st.session_state.pop("pending_prompt", None)
prompt = pending or st.chat_input("Message LocalGPT")

if prompt:
    history_messages = list(messages)
    if pending and history_messages and history_messages[-1]["role"] == "user" and history_messages[-1]["content"] == prompt:
        history_messages = history_messages[:-1]
    history = [{"role": m["role"], "content": m["content"]} for m in history_messages]
    sources = []
    retrieved_context = ""
    if use_documents and documents:
        query = rewrite_query(prompt, history[-4:])
        try:
            store = VectorStore(DATA / "rag" / active_id)
            sources = retrieval_context(store, query, embedder().encode([query])[0],
                                        retrieval_top_k, int(context_budget))
            retrieved_context = format_context(sources)
        except Exception as exc:
            st.warning(f"Document retrieval failed: {exc}")
    history = trim_history(history, resources()[1], int(context_budget),
                           reserve_tokens=max_tokens)
    model_messages = build_messages(system_prompt, history, prompt, retrieved_context)

    if not pending:
        DB.add_message(active_id, "user", prompt, now())
    if len(messages) == 0:
        DB.upsert_chat(active_id, auto_title(prompt), system_prompt,
                       {"temperature": temperature, "top_k": top_k,
                        "top_p": top_p, "max_new_tokens": max_tokens,
                        "retrieval_top_k": retrieval_top_k,
                        "context_token_budget": int(context_budget)},
                       chat["created_at"], now())

    model, tokenizer, device = resources()
    response_parts: list[str] = []
    steps = []
    assistant_id = DB.add_message(active_id, "assistant", "", now(),
                                   {"temperature": temperature}, sources)
    st.session_state["assistant_partial_id"] = assistant_id
    st.session_state["assistant_partial_text"] = ""
    st.session_state["generating"] = True
    saved_partial = False
    try:
        # Keep streaming output inside an assistant chat container. Saving and
        # rerunning once after the generator finishes prevents reruns from
        # interrupting individual terminal events and hiding the transcript.
        with st.chat_message("assistant"):
            placeholder = st.empty()
            for event in stream_messages(model, tokenizer, model_messages, device,
                                         temperature, top_k, top_p, max_tokens):
                if event["type"] == "step":
                    response_parts.append(event["text"])
                    steps.append(event["step"])
                    placeholder.markdown("".join(response_parts) + "▌")
                    st.session_state["assistant_partial_text"] = "".join(response_parts)
                    if len(response_parts) % 3 == 0:
                        DB.update_message(assistant_id, "".join(response_parts))
                else:
                    trace = {"prompt": event["rendered_prompt"],
                             "model_input_ids": event["model_input_ids"],
                             "generated_ids": event["generated_ids"],
                             "user_prompt": prompt,
                             "steps": event["steps"]} if xray_enabled else {}
                    full_response = "".join(response_parts)
                    placeholder.markdown(full_response)
                    DB.update_message_full(assistant_id, full_response,
                                           {"temperature": temperature}, sources, trace)
                    saved_partial = True
                    st.session_state.pop("assistant_partial_id", None)
                    st.session_state.pop("assistant_partial_text", None)
                    st.session_state.pop("generating", None)
        st.rerun()
    except RerunException:
        if response_parts and not saved_partial:
            DB.update_message_full(assistant_id, "".join(response_parts),
                                   {"temperature": temperature, "partial": True}, sources)
        st.session_state.pop("stop_requested", None)
        st.session_state.pop("pending_prompt", None)
        raise
    except BaseException as exc:
        # Streamlit reruns and cancellations raise exceptions derived outside
        # Exception. Save in finally-style cleanup without making more UI calls.
        if response_parts and not saved_partial:
            DB.update_message_full(assistant_id, "".join(response_parts),
                                   {"temperature": temperature, "partial": True}, sources)
        st.session_state.pop("stop_requested", None)
        st.session_state.pop("pending_prompt", None)
        if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
    except Exception as exc:
        if response_parts:
            DB.update_message_full(assistant_id, "".join(response_parts),
                                   {"temperature": temperature, "partial": True}, sources)
        st.error(f"Generation failed or was cancelled: {exc}")
