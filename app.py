"""
app.py — DocMind: production-ready Streamlit RAG application.
Uses MongoDB Atlas for persistent document storage.
"""

import logging

import streamlit as st
from sentence_transformers import SentenceTransformer

from config import cfg
from rag_engine import AtlasDocumentStore, RAGEngine, chunk_text, extract_text, file_hash

logger = logging.getLogger("rag_app.ui")

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=cfg.app_title,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — refined dark terminal aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.stApp {
    background: #0f1117;
    color: #e8e6e1;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #1e2535;
}
[data-testid="stSidebar"] * { color: #c8c6c0 !important; }

/* ── Hide default header decoration ── */
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem; }

/* ── App title ── */
.app-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    color: #f0c040;
    letter-spacing: -0.5px;
    margin-bottom: 0.1rem;
}
.app-subtitle {
    font-size: 0.85rem;
    color: #6b7280;
    margin-bottom: 1.5rem;
}

/* ── Chat messages ── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1.2rem;
    padding: 0.5rem 0 1.5rem 0;
}

.msg-user {
    display: flex;
    justify-content: flex-end;
}
.msg-user .bubble {
    background: #1e3a5f;
    border: 1px solid #2563a8;
    color: #c8dff8;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1.1rem;
    max-width: 72%;
    font-size: 0.93rem;
    line-height: 1.6;
}

.msg-ai {
    display: flex;
    justify-content: flex-start;
    gap: 0.6rem;
    align-items: flex-start;
}
.ai-avatar {
    width: 28px; height: 28px;
    background: #f0c040;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.8rem;
    flex-shrink: 0;
    margin-top: 2px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
    color: #0f1117;
}
.msg-ai .bubble {
    background: #161b27;
    border: 1px solid #1e2535;
    color: #e8e6e1;
    border-radius: 4px 18px 18px 18px;
    padding: 0.85rem 1.1rem;
    max-width: 78%;
    font-size: 0.93rem;
    line-height: 1.7;
}

/* ── Source pills ── */
.source-row {
    display: flex; flex-wrap: wrap; gap: 0.4rem;
    margin-top: 0.6rem;
}
.source-pill {
    background: #1a2235;
    border: 1px solid #2a3550;
    border-radius: 20px;
    padding: 0.2rem 0.6rem;
    font-size: 0.73rem;
    font-family: 'IBM Plex Mono', monospace;
    color: #7a9cc0;
}

/* ── Score badge ── */
.score-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #4b7a5c;
    background: #0d1f15;
    border: 1px solid #1a3525;
    border-radius: 4px;
    padding: 0 0.35rem;
    margin-left: 0.4rem;
}

/* ── Status bar ── */
.status-ok   { color: #4ade80; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }
.status-warn { color: #f0c040; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }
.status-err  { color: #f87171; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }

/* ── Cache badge ── */
.cache-badge {
    display: inline-block;
    background: #0d2010;
    border: 1px solid #1a4025;
    border-radius: 6px;
    color: #4ade80;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    padding: 0.1rem 0.5rem;
    margin-top: 0.3rem;
}

/* ── Input area ── */
.stTextInput > div > div > input {
    background: #161b27 !important;
    border: 1px solid #1e2535 !important;
    border-radius: 12px !important;
    color: #e8e6e1 !important;
    padding: 0.65rem 1rem !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.93rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #f0c040 !important;
    box-shadow: 0 0 0 2px rgba(240,192,64,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #1a2235 !important;
    color: #c8c6c0 !important;
    border: 1px solid #2a3550 !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.83rem !important;
    padding: 0.35rem 0.9rem !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    border-color: #f0c040 !important;
    color: #f0c040 !important;
}

/* ── Expander (source chunks) ── */
details { border: 1px solid #1e2535 !important; border-radius: 10px !important; margin-top: 0.8rem; }
summary { color: #6b7280 !important; font-size: 0.8rem !important; padding: 0.5rem 0.8rem !important; }
details[open] summary { color: #a8a5a0 !important; }

/* ── Divider ── */
hr { border-color: #1e2535 !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #161b27;
    border: 1px dashed #2a3550;
    border-radius: 10px;
    padding: 0.5rem;
}

/* ── Metric ── */
[data-testid="metric-container"] {
    background: #161b27;
    border: 1px solid #1e2535;
    border-radius: 10px;
    padding: 0.6rem 0.9rem;
}
[data-testid="metric-container"] label { color: #6b7280 !important; font-size: 0.75rem !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f0c040 !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 1.3rem !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #f0c040 !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Validate config early
# ---------------------------------------------------------------------------
errors = cfg.validate()
if errors:
    for e in errors:
        st.error(f"⚠️ Configuration error: {e}")
    st.stop()


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedding_model() -> SentenceTransformer:
    logger.info("Loading embedding model: %s", cfg.embedding_model)
    return SentenceTransformer(cfg.embedding_model)


@st.cache_resource(show_spinner="Connecting to MongoDB Atlas…")
def get_atlas_store() -> AtlasDocumentStore:
    return AtlasDocumentStore()


@st.cache_resource(show_spinner=False)
def get_rag_engine() -> RAGEngine:
    store = get_atlas_store()
    return RAGEngine(store)


embedding_model = load_embedding_model()
atlas_store = get_atlas_store()
rag_engine = get_rag_engine()


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "chat_history": [],        # [{"role": ..., "content": ...}]
        "file_hash": None,
        "file_name": None,
        "chunk_count": 0,
        "from_cache": False,       # True if doc was already in Atlas
        "error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="app-title">📄 DocMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Document Intelligence</div>', unsafe_allow_html=True)
    st.divider()

    # --- File upload ---
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file:
        raw_bytes = uploaded_file.getvalue()
        fhash = file_hash(raw_bytes)

        if fhash != st.session_state.file_hash:
            # Check Atlas first — skip re-embedding if already stored
            if atlas_store.document_exists(fhash):
                chunk_count = atlas_store.get_chunk_count(fhash)
                st.session_state.file_hash = fhash
                st.session_state.file_name = uploaded_file.name
                st.session_state.chunk_count = chunk_count
                st.session_state.chat_history = []
                st.session_state.from_cache = True
                st.session_state.error = None
                logger.info(
                    "Document '%s' already in Atlas (%d chunks). Skipping re-indexing.",
                    uploaded_file.name, chunk_count,
                )
            else:
                # New file — embed and store in Atlas
                with st.spinner("Indexing document…"):
                    try:
                        text = extract_text(uploaded_file)
                        chunks = chunk_text(text)

                        embeddings = embedding_model.encode(
                            chunks,
                            show_progress_bar=False,
                            batch_size=32,
                        )
                        import numpy as np
                        embeddings = embeddings.astype(np.float32)

                        atlas_store.store_chunks(fhash, uploaded_file.name, chunks, embeddings)

                        st.session_state.file_hash = fhash
                        st.session_state.file_name = uploaded_file.name
                        st.session_state.chunk_count = len(chunks)
                        st.session_state.chat_history = []
                        st.session_state.from_cache = False
                        st.session_state.error = None
                        logger.info(
                            "Indexed and stored '%s': %d chunks.",
                            uploaded_file.name, len(chunks),
                        )

                    except Exception as exc:
                        st.session_state.error = str(exc)
                        logger.error("Indexing error: %s", exc)

    # --- Document status ---
    st.divider()
    st.markdown("**Document**")
    if st.session_state.file_hash:
        st.markdown('<span class="status-ok">● Indexed</span>', unsafe_allow_html=True)
        st.caption(f"📄 {st.session_state.file_name}")
        if st.session_state.from_cache:
            st.markdown('<span class="cache-badge">⚡ Loaded from Atlas cache</span>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Chunks", st.session_state.chunk_count)
        with col2:
            st.metric("Turns", len(st.session_state.chat_history) // 2)
    elif st.session_state.error:
        st.markdown('<span class="status-err">● Error</span>', unsafe_allow_html=True)
        st.caption(st.session_state.error)
    else:
        st.markdown('<span class="status-warn">● No document loaded</span>', unsafe_allow_html=True)

    # --- Settings ---
    st.divider()
    st.markdown("**Retrieval settings**")
    cfg.top_k = st.slider("Chunks to retrieve", 1, 8, cfg.top_k)
    cfg.similarity_threshold = st.slider("Similarity threshold", 0.05, 0.60, cfg.similarity_threshold, 0.05)

    st.divider()
    if st.button("🗑  Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.markdown(f'<span class="status-ok">Model: {cfg.groq_model}</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-ok">Store: MongoDB Atlas</span>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.markdown('<div class="app-title">DocMind</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Ask anything about your document</div>', unsafe_allow_html=True)

# --- Render chat history ---
chat_html = '<div class="chat-container">'

if not st.session_state.chat_history:
    if st.session_state.file_hash:
        chat_html += '<p style="color:#4b556a;font-size:0.88rem;">Document indexed. Ask your first question below ↓</p>'
    else:
        chat_html += '<p style="color:#4b556a;font-size:0.88rem;">Upload a PDF in the sidebar to get started.</p>'

for msg in st.session_state.chat_history:
    role = msg["role"]
    content = msg["content"]
    import html as _html
    safe_content = _html.escape(content).replace("\n", "<br>")

    if role == "user":
        chat_html += f'''
        <div class="msg-user">
            <div class="bubble">{safe_content}</div>
        </div>'''
    else:
        sources_html = ""
        if "sources" in msg:
            sources_html = '<div class="source-row">'
            for s in msg["sources"]:
                score_pct = int(s["score"] * 100)
                sources_html += f'<span class="source-pill">src {s["index"]+1} <span class="score-badge">{score_pct}%</span></span>'
            sources_html += '</div>'
        chat_html += f'''
        <div class="msg-ai">
            <div class="ai-avatar">AI</div>
            <div class="bubble">{safe_content}{sources_html}</div>
        </div>'''

chat_html += '</div>'
st.markdown(chat_html, unsafe_allow_html=True)

# --- Source chunk expander for last AI message ---
if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "assistant":
    last = st.session_state.chat_history[-1]
    if last.get("sources"):
        with st.expander(f"View {len(last['sources'])} retrieved source chunks"):
            for i, s in enumerate(last["sources"]):
                score_pct = int(s["score"] * 100)
                st.markdown(f"**Source {i+1}** — similarity `{score_pct}%`")
                st.code(s["text"], language=None)
                if i < len(last["sources"]) - 1:
                    st.divider()

st.divider()

# --- Input row ---
col_input, col_send = st.columns([9, 1])

with col_input:
    query = st.text_input(
        "question",
        placeholder="Ask a question about the document…",
        label_visibility="collapsed",
        key="query_input",
        disabled=st.session_state.file_hash is None,
    )

with col_send:
    send = st.button("→", disabled=st.session_state.file_hash is None)

# --- Process query ---
if (query and send) or (query and query != st.session_state.get("_last_query", "")):
    st.session_state._last_query = query

    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.spinner("Thinking…"):
        try:
            result = rag_engine.answer(
                query=query,
                file_hash=st.session_state.file_hash,
                embedding_model=embedding_model,
                chat_history=[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_history[:-1]
                ],
            )

            ai_msg = {
                "role": "assistant",
                "content": result.answer,
                "sources": [
                    {"text": c.text, "score": c.score, "index": c.index}
                    for c in result.chunks
                ] if result.used_context else [],
            }
            st.session_state.chat_history.append(ai_msg)
            logger.info(
                "Answered query: '%s…' (%d sources used)",
                query[:60], len(ai_msg["sources"]),
            )

        except Exception as exc:
            err_msg = f"Error: {exc}"
            st.session_state.chat_history.append({"role": "assistant", "content": err_msg, "sources": []})
            logger.error("Query error: %s", exc)

    st.rerun()