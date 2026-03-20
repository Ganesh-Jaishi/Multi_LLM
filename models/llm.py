"""
models/llm.py — Unified LLM interface supporting OpenAI, Groq, and Google Gemini.
Each provider is wrapped in its own class with a common `.chat()` method.
"""

import logging
from config.config import (
    OPENAI_API_KEY, GROQ_API_KEY, GEMINI_API_KEY,
    OPENAI_MODEL, GROQ_MODEL, GEMINI_MODEL,
    DEFAULT_TEMPERATURE,
)

logger = logging.getLogger(__name__)


# ── Base Class ────────────────────────────────────────────────────────────────

class BaseLLM:
    """Abstract base for all LLM providers."""

    def chat(self, messages: list[dict], max_tokens: int = 512) -> str:
        raise NotImplementedError


# ── OpenAI ────────────────────────────────────────────────────────────────────

class OpenAILLM(BaseLLM):
    def __init__(self, api_key: str = OPENAI_API_KEY, model: str = OPENAI_MODEL):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            self.model  = model
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

    def chat(self, messages: list[dict], max_tokens: int = 512) -> str:
        try:
            response = self.client.chat.completions.create(
                model       = self.model,
                messages    = messages,
                temperature = DEFAULT_TEMPERATURE,
                max_tokens  = max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("OpenAI error: %s", e)
            return f"❌ OpenAI error: {e}"


# ── Groq ──────────────────────────────────────────────────────────────────────

class GroqLLM(BaseLLM):
    def __init__(self, api_key: str = GROQ_API_KEY, model: str = GROQ_MODEL):
        try:
            from groq import Groq
            self.client = Groq(api_key=api_key)
            self.model  = model
        except ImportError:
            raise ImportError("groq package not installed. Run: pip install groq")

    def chat(self, messages: list[dict], max_tokens: int = 512) -> str:
        try:
            response = self.client.chat.completions.create(
                model       = self.model,
                messages    = messages,
                temperature = DEFAULT_TEMPERATURE,
                max_tokens  = max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("Groq error: %s", e)
            return f"❌ Groq error: {e}"


# ── Google Gemini ─────────────────────────────────────────────────────────────

class GeminiLLM(BaseLLM):
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = GEMINI_MODEL):
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model_name = model
            self.genai      = genai
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. Run: pip install google-generativeai"
            )

    def chat(self, messages: list[dict], max_tokens: int = 512) -> str:
        try:
            model = self.genai.GenerativeModel(self.model_name)
            # Convert OpenAI-style messages to Gemini format
            history   = []
            last_user = ""
            for msg in messages:
                role    = "user" if msg["role"] == "user" else "model"
                content = msg["content"]
                if msg["role"] == "system":
                    # Prepend system prompt to first user message
                    last_user = content + "\n\n"
                    continue
                if role == "user":
                    history.append({"role": "user", "parts": [last_user + content]})
                    last_user = ""
                else:
                    history.append({"role": "model", "parts": [content]})

            chat    = model.start_chat(history=history[:-1] if len(history) > 1 else [])
            last_q  = history[-1]["parts"][0] if history else "Hello"
            resp    = chat.send_message(
                last_q,
                generation_config=self.genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=DEFAULT_TEMPERATURE,
                ),
            )
            return resp.text.strip()
        except Exception as e:
            logger.error("Gemini error: %s", e)
            return f"❌ Gemini error: {e}"


# ── Factory ───────────────────────────────────────────────────────────────────

def get_llm(provider: str) -> BaseLLM:
    """
    Returns an LLM instance for the given provider name.
    provider: "openai" | "groq" | "gemini"
    """
    providers = {
        "openai": OpenAILLM,
        "groq":   GroqLLM,
        "gemini": GeminiLLM,
    }
    if provider not in providers:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(providers)}")
    return providers[provider]()
