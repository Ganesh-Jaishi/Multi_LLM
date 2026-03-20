# 🤖 ganeshbot — Intelligent Chatbot

A production-grade Streamlit chatbot built for the **NeoStats: The Chatbot Blueprint** challenge.

## Features

| Feature | Description |
|---|---|
| 🧠 Multi-LLM | OpenAI GPT-3.5, Groq LLaMA-3, Google Gemini 1.5 |
| 📄 RAG | Upload PDFs/TXTs/DOCXs and chat with them (FAISS + sentence-transformers) |
| 🌐 Web Search | Real-time DuckDuckGo search (SerpAPI fallback) |
| ⚡ Concise Mode | Short, direct answers |
| 📖 Detailed Mode | In-depth, structured responses |
| 💾 Export | Download chat history as .txt |

## Project Structure

```
project/
├── config/
│   └── config.py          ← API keys & settings (env vars)
├── models/
│   ├── llm.py             ← OpenAI / Groq / Gemini wrappers
│   └── embeddings.py      ← Sentence-transformers embedding model
├── utils/
│   ├── rag_utils.py       ← Text extraction, chunking, FAISS vector store
│   ├── search_utils.py    ← DuckDuckGo / SerpAPI web search
│   ├── response_utils.py  ← System prompts, response mode logic
│   └── chat_utils.py      ← Message history management
├── app.py                 ← Main Streamlit UI
└── requirements.txt
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API keys

Set at least one LLM provider key as an environment variable:

```bash
# Linux / macOS
export GROQ_API_KEY="your-groq-key"
export OPENAI_API_KEY="your-openai-key"      # optional
export GEMINI_API_KEY="your-gemini-key"      # optional
export SERPAPI_KEY="your-serpapi-key"        # optional (web search fallback)
```

> **Windows (PowerShell)**:
> ```powershell
> $env:GROQ_API_KEY = "your-groq-key"
> ```

### 3. Run the app

```bash
streamlit run app.py
```

## Streamlit Cloud Deployment

1. Push this repo to GitHub (without `.env` or secrets).
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) and connect the repo.
3. Add secrets in **Settings → Secrets**:

```toml
GROQ_API_KEY   = "your-groq-key"
OPENAI_API_KEY = "your-openai-key"
GEMINI_API_KEY = "your-gemini-key"
```

4. Deploy and share the link!

## Getting API Keys (Free Tiers)

| Provider | URL | Free Tier |
|---|---|---|
| **Groq** | [console.groq.com](https://console.groq.com) | ✅ Yes (generous) |
| **OpenAI** | [platform.openai.com](https://platform.openai.com) | Paid |
| **Gemini** | [aistudio.google.com](https://aistudio.google.com) | ✅ Yes |

> 💡 **Recommended**: Start with **Groq** — it's free, fast, and requires no credit card.

## Architecture

```
User Input
    │
    ├─► RAG Pipeline (if docs uploaded)
    │       └─► FAISS semantic search → Top-K chunks
    │
    ├─► Web Search (if enabled)
    │       └─► DuckDuckGo → Top-5 results
    │
    └─► LLM (OpenAI / Groq / Gemini)
            ├─ System prompt (Concise / Detailed mode)
            ├─ Conversation history
            ├─ User query + retrieved context
            └─► Response
```
