"""
app.py — ganeshbot: Intelligent Chatbot
=====================================
Features:
  ✅ Multi-provider LLM support (OpenAI / Groq / Gemini)
  ✅ RAG — upload docs and chat with them (FAISS + sentence-transformers)
  ✅ Live web search (DuckDuckGo / SerpAPI)
  ✅ Concise / Detailed response modes
  ✅ Conversation history with export
"""

import logging
import streamlit as st

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Page Config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title = "ganeshbot",
    page_icon  = "🤖",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Imports ───────────────────────────────────────────────────────────────────
from config.config import DEFAULT_PROVIDER
from models.llm import get_llm
from utils.rag_utils import (
    extract_text_from_file, chunk_text, FAISSVectorStore, build_rag_context
)
from utils.search_utils import web_search, format_search_context
from utils.response_utils import build_system_prompt, get_max_tokens, inject_context
from utils.chat_utils import build_messages, trim_history

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* ── Root palette ── */
:root {
    --bg-primary:    #0d0f14;
    --bg-secondary:  #141720;
    --bg-card:       #1a1e2e;
    --accent:        #6c63ff;
    --accent-glow:   #6c63ff33;
    --accent-2:      #00d4aa;
    --text-primary:  #e8eaf0;
    --text-muted:    #7a7f99;
    --border:        #252a3d;
    --user-bubble:   #1e2440;
    --bot-bubble:    #141a2e;
    --success:       #00d4aa;
    --warning:       #ffb347;
    --danger:        #ff5f6d;
}

/* ── App background ── */
.stApp {
    background: var(--bg-primary);
    color: var(--text-primary);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--text-primary);
}

/* ── Header ── */
.neo-header {
    background: linear-gradient(135deg, #0d0f14 0%, #1a1440 50%, #0d1525 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
    box-shadow: 0 0 40px var(--accent-glow);
}
.neo-header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6c63ff, #00d4aa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.neo-header p {
    color: var(--text-muted);
    margin: 4px 0 0;
    font-size: 0.9rem;
}

/* ── Status badges ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-rag    { background: #6c63ff22; color: #a29bff; border: 1px solid #6c63ff44; }
.badge-search { background: #00d4aa22; color: #00d4aa; border: 1px solid #00d4aa44; }
.badge-mode   { background: #ffb34722; color: #ffb347; border: 1px solid #ffb34744; }

/* ── Chat messages ── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding: 8px 0;
}
.chat-message {
    display: flex;
    gap: 12px;
    animation: fadeUp 0.3s ease both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.chat-message.user    { flex-direction: row-reverse; }
.chat-avatar {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}
.avatar-user { background: var(--accent);   box-shadow: 0 0 12px var(--accent-glow); }
.avatar-bot  { background: var(--bg-card);  border: 1px solid var(--border); }
.chat-bubble {
    max-width: 75%;
    padding: 14px 18px;
    border-radius: 14px;
    line-height: 1.6;
    font-size: 0.93rem;
}
.bubble-user {
    background: var(--user-bubble);
    border: 1px solid #2a3060;
    border-top-right-radius: 4px;
    color: var(--text-primary);
}
.bubble-bot {
    background: var(--bot-bubble);
    border: 1px solid var(--border);
    border-top-left-radius: 4px;
    color: var(--text-primary);
}
.bubble-bot code {
    font-family: 'JetBrains Mono', monospace;
    background: #0d0f1a;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 0.85em;
    color: #a29bff;
}
.bubble-bot pre {
    background: #0d0f1a;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    overflow-x: auto;
}
.msg-meta {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 5px;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* ── Context cards ── */
.context-card {
    background: #0d1020;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-top: 10px;
    font-size: 0.82rem;
    color: var(--text-muted);
}
.context-card summary {
    cursor: pointer;
    color: var(--text-muted);
    font-weight: 500;
}

/* ── Input area ── */
.stChatInputContainer {
    background: var(--bg-secondary) !important;
    border-top: 1px solid var(--border) !important;
}

/* ── Selectbox / radio styling ── */
.stSelectbox > div > div, .stRadio > div {
    background: var(--bg-card);
    border-radius: 8px;
}

/* ── Divider ── */
hr { border-color: var(--border); }

/* ── File uploader ── */
.stFileUploader {
    background: var(--bg-card) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialisation ──────────────────────────────────────────────

def init_session():
    defaults = {
        "messages":        [],   # {"role", "content", "meta"} list
        "vector_store":    None,
        "llm":             None,
        "provider":        DEFAULT_PROVIDER,
        "response_mode":   "concise",
        "web_search_on":   False,
        "rag_active":      False,
        "indexed_files":   [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.divider()

    # -- LLM Provider
    st.markdown("### 🧠 LLM Provider")
    provider = st.selectbox(
        "Choose model provider",
        ["groq", "openai", "gemini"],
        index=["groq", "openai", "gemini"].index(st.session_state.provider),
        label_visibility="collapsed",
    )
    if provider != st.session_state.provider:
        st.session_state.provider = provider
        st.session_state.llm      = None   # force reload

    st.divider()

    # -- Response Mode
    st.markdown("### 💬 Response Mode")
    mode = st.radio(
        "response_mode_radio",
        options    = ["concise", "detailed"],
        index      = 0 if st.session_state.response_mode == "concise" else 1,
        format_func= lambda x: "⚡ Concise" if x == "concise" else "📖 Detailed",
        label_visibility = "collapsed",
    )
    st.session_state.response_mode = mode
    st.caption(
        "⚡ **Concise**: Short, direct answers\n\n📖 **Detailed**: In-depth explanations"
    )

    st.divider()

    # -- Web Search
    st.markdown("### 🌐 Live Web Search")
    ws = st.toggle("Enable web search", value=st.session_state.web_search_on)
    st.session_state.web_search_on = ws
    if ws:
        st.success("Web search enabled — DuckDuckGo / SerpAPI")

    st.divider()

    # -- RAG Document Upload
    st.markdown("### 📄 Knowledge Base (RAG)")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type    = ["txt", "pdf", "docx"],
        accept_multiple_files = True,
        label_visibility      = "collapsed",
    )

    if uploaded_files:
        new_files = [
            f for f in uploaded_files
            if f.name not in st.session_state.indexed_files
        ]
        if new_files:
            with st.spinner("Indexing documents…"):
                try:
                    if st.session_state.vector_store is None:
                        st.session_state.vector_store = FAISSVectorStore()

                    for uf in new_files:
                        text   = extract_text_from_file(uf)
                        chunks = chunk_text(text)
                        if chunks:
                            st.session_state.vector_store.add(chunks, source_name=uf.name)
                            st.session_state.indexed_files.append(uf.name)
                            logger.info("Indexed %d chunks from '%s'.", len(chunks), uf.name)
                        else:
                            st.warning(f"⚠️ Could not extract text from {uf.name}")

                    st.session_state.rag_active = True
                    st.success(f"✅ Indexed {len(st.session_state.indexed_files)} file(s)")
                except Exception as e:
                    st.error(f"RAG indexing error: {e}")
                    logger.error("RAG error: %s", e)

    if st.session_state.indexed_files:
        st.caption("📚 Indexed files:")
        for fn in st.session_state.indexed_files:
            st.markdown(f"&nbsp;&nbsp;• `{fn}`")

    if st.session_state.rag_active:
        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.vector_store  = None
            st.session_state.rag_active    = False
            st.session_state.indexed_files = []
            st.rerun()

    st.divider()

    # -- Clear Chat
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # -- Export Chat
    if st.session_state.messages:
        chat_text = "\n\n".join(
            f"[{m['role'].upper()}] {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            "💾 Export Chat (.txt)",
            data      = chat_text,
            file_name = "ganeshbot_chat.txt",
            mime      = "text/plain",
            use_container_width = True,
        )

    st.divider()
    st.markdown(
        "<div style='color:#7a7f99;font-size:0.75rem;text-align:center'>"
        "ganeshbot · Built with ❤️ for NeoStats<br>Powered by Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="neo-header">
    <div style="font-size:2.5rem">🤖</div>
    <div>
        <h1>ganeshbot</h1>
        <p>Intelligent Chatbot · RAG · Web Search · Multi-LLM</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Active-feature badges
badges_html = ""
if st.session_state.rag_active:
    badges_html += f'<span class="badge badge-rag">📄 RAG Active ({len(st.session_state.indexed_files)} docs)</span> '
if st.session_state.web_search_on:
    badges_html += '<span class="badge badge-search">🌐 Web Search On</span> '
badges_html += f'<span class="badge badge-mode">{"⚡ Concise" if st.session_state.response_mode == "concise" else "📖 Detailed"}</span> '
badges_html += f'<span class="badge badge-mode">🧠 {st.session_state.provider.upper()}</span>'

if badges_html:
    st.markdown(badges_html, unsafe_allow_html=True)
    st.markdown("")


# ── Render chat history ───────────────────────────────────────────────────────

def render_message(msg: dict):
    role    = msg["role"]
    content = msg["content"]
    meta    = msg.get("meta", {})

    if role == "user":
        st.markdown(f"""
<div class="chat-message user">
    <div class="chat-avatar avatar-user">👤</div>
    <div>
        <div class="chat-bubble bubble-user">{content}</div>
    </div>
</div>""", unsafe_allow_html=True)
    else:
        meta_parts = []
        if meta.get("rag"):    meta_parts.append("📄 RAG")
        if meta.get("search"): meta_parts.append("🌐 Web")
        meta_str = " · ".join(meta_parts) if meta_parts else ""

        st.markdown(f"""
<div class="chat-message bot">
    <div class="chat-avatar avatar-bot">🤖</div>
    <div style="flex:1">
        <div class="chat-bubble bubble-bot">{content}</div>
        {f'<div class="msg-meta">{meta_str}</div>' if meta_str else ''}
    </div>
</div>""", unsafe_allow_html=True)

        # Show retrieved context in an expander
        if meta.get("rag_context"):
            with st.expander("📚 Retrieved document context", expanded=False):
                st.markdown(meta["rag_context"])
        if meta.get("search_context"):
            with st.expander("🌐 Web search results", expanded=False):
                st.markdown(meta["search_context"])


for msg in st.session_state.messages:
    render_message(msg)


# ── Chat Input & Response Pipeline ───────────────────────────────────────────

if prompt := st.chat_input("Ask me anything…"):

    # 1. Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message({"role": "user", "content": prompt})

    # 2. Load / reuse LLM
    if st.session_state.llm is None:
        try:
            st.session_state.llm = get_llm(st.session_state.provider)
        except Exception as e:
            st.error(f"Failed to load LLM ({st.session_state.provider}): {e}")
            st.stop()

    llm = st.session_state.llm

    # 3. Build context
    rag_context    = ""
    search_context = ""

    # 3a. RAG retrieval
    if st.session_state.rag_active and st.session_state.vector_store:
        with st.spinner("🔍 Searching knowledge base…"):
            try:
                results     = st.session_state.vector_store.search(prompt)
                rag_context = build_rag_context(results)
            except Exception as e:
                logger.error("RAG search error: %s", e)
                st.warning(f"RAG retrieval failed: {e}")

    # 3b. Web search
    if st.session_state.web_search_on:
        with st.spinner("🌐 Searching the web…"):
            try:
                results        = web_search(prompt)
                search_context = format_search_context(results)
            except Exception as e:
                logger.error("Web search error: %s", e)
                st.warning(f"Web search failed: {e}")

    # 4. Build prompt
    mode           = st.session_state.response_mode
    system_prompt  = build_system_prompt(
        mode       = mode,
        has_rag    = bool(rag_context),
        has_search = bool(search_context),
    )
    combined_ctx   = "\n\n".join(filter(None, [rag_context, search_context]))
    user_with_ctx  = inject_context(prompt, combined_ctx)

    history_for_llm = trim_history([
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]   # exclude current user message
    ])

    messages_payload = build_messages(system_prompt, history_for_llm, user_with_ctx)
    max_tokens       = get_max_tokens(mode)

    # 5. Call LLM
    with st.spinner("🤖 Thinking…"):
        try:
            reply = llm.chat(messages_payload, max_tokens=max_tokens)
        except Exception as e:
            reply = f"❌ An error occurred: {e}"
            logger.error("LLM call failed: %s", e)

    # 6. Store & render assistant message
    meta = {
        "rag":            bool(rag_context),
        "search":         bool(search_context),
        "rag_context":    rag_context,
        "search_context": search_context,
    }
    bot_msg = {"role": "assistant", "content": reply, "meta": meta}
    st.session_state.messages.append(bot_msg)
    render_message(bot_msg)


# ── Empty state ───────────────────────────────────────────────────────────────

if not st.session_state.messages:
    st.markdown("""
<div style="text-align:center; padding: 60px 20px; color: #7a7f99;">
    <div style="font-size: 4rem; margin-bottom: 16px;">💬</div>
    <h3 style="color: #a0a8cc; font-weight: 500;">Start a conversation</h3>
    <p style="max-width: 480px; margin: 0 auto; font-size: 0.9rem;">
        Ask me anything! Upload documents for RAG-powered answers,
        enable web search for real-time info, or just chat.
    </p>
    <div style="margin-top: 28px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;">
        <div style="background:#1a1e2e;border:1px solid #252a3d;border-radius:10px;padding:12px 20px;font-size:0.85rem;">
            💡 "Summarize the uploaded PDF"
        </div>
        <div style="background:#1a1e2e;border:1px solid #252a3d;border-radius:10px;padding:12px 20px;font-size:0.85rem;">
            🌐 "What's the latest in AI today?"
        </div>
        <div style="background:#1a1e2e;border:1px solid #252a3d;border-radius:10px;padding:12px 20px;font-size:0.85rem;">
            🧠 "Explain quantum computing"
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
