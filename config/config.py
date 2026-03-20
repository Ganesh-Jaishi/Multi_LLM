"""
config.py — Centralized configuration for API keys and app settings.
All sensitive keys are read from environment variables.
Set them in your shell or a .env file before running the app.
"""

import os

def _get_secret(key: str) -> str:
    """
    Read a secret from:
      1. Environment variables (local dev / CI)
      2. Streamlit secrets (Streamlit Cloud deployment)
    Returns empty string if not found.
    """
    val = os.environ.get(key, "")
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(key, "")
    except Exception:
        return ""

# ── LLM Provider API Keys ─────────────────────────────────────────────────────
OPENAI_API_KEY  = _get_secret("OPENAI_API_KEY")
GROQ_API_KEY    = _get_secret("GROQ_API_KEY")
GEMINI_API_KEY  = _get_secret("GEMINI_API_KEY")

# ── Web Search ────────────────────────────────────────────────────────────────
SERPAPI_KEY     = _get_secret("SERPAPI_KEY")
TAVILY_API_KEY  = _get_secret("TAVILY_API_KEY")

# ── Embedding / RAG Settings ──────────────────────────────────────────────────
EMBEDDING_MODEL         = "all-MiniLM-L6-v2"   # Sentence-transformers model
CHUNK_SIZE              = 500                   # Characters per document chunk
CHUNK_OVERLAP           = 50                    # Overlap between chunks
TOP_K_RESULTS           = 4                     # Number of chunks to retrieve

# ── LLM Default Settings ──────────────────────────────────────────────────────
DEFAULT_PROVIDER        = "groq"              # "openai" | "groq" | "gemini"
DEFAULT_TEMPERATURE     = 0.7
MAX_TOKENS_CONCISE      = 300
MAX_TOKENS_DETAILED     = 1200

# ── Model Names ───────────────────────────────────────────────────────────────
OPENAI_MODEL    = "gpt-3.5-turbo"
GROQ_MODEL      = "llama-3.1-8b-instant"
GEMINI_MODEL    = "gemini-1.5-flash"

# ── App Metadata ──────────────────────────────────────────────────────────────
APP_TITLE       = "ganeshbot — Intelligent Chatbot"
APP_ICON        = "🤖"
