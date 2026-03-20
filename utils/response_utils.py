"""
utils/response_utils.py — Response mode management and system prompt construction.

Modes:
  concise  — Short, direct answers (≤ 3 sentences)
  detailed — In-depth, structured explanations
"""

from config.config import MAX_TOKENS_CONCISE, MAX_TOKENS_DETAILED

# ── System Prompt Templates ───────────────────────────────────────────────────

_BASE_SYSTEM = """You are ganeshbot, an intelligent assistant built by NeoStats.
You are helpful, accurate, and thoughtful. You answer questions clearly and cite
relevant context when provided."""

_CONCISE_ADDENDUM = """
RESPONSE MODE: CONCISE
Keep your answer brief — ideally 1-3 sentences. No bullet points or headers.
Get straight to the point and stop once the core answer is given."""

_DETAILED_ADDENDUM = """
RESPONSE MODE: DETAILED
Provide a thorough, well-structured response. Use headings, bullet points, or
numbered steps where appropriate. Include relevant background, nuances, and
examples to help the user fully understand the topic."""

_RAG_ADDENDUM = """
You have been given document excerpts below. Use them as your primary source of
truth. If the excerpts don't contain the answer, say so and answer from your
general knowledge."""

_SEARCH_ADDENDUM = """
You have been given live web search results below. Use these as the most current
source of information. Cite sources where helpful."""


# ── Public Helpers ────────────────────────────────────────────────────────────

def build_system_prompt(
    mode:         str  = "concise",   # "concise" | "detailed"
    has_rag:      bool = False,
    has_search:   bool = False,
) -> str:
    """
    Construct a full system prompt based on the active mode and context sources.
    """
    parts = [_BASE_SYSTEM]

    if mode == "detailed":
        parts.append(_DETAILED_ADDENDUM)
    else:
        parts.append(_CONCISE_ADDENDUM)

    if has_rag:
        parts.append(_RAG_ADDENDUM)
    if has_search:
        parts.append(_SEARCH_ADDENDUM)

    return "\n".join(parts)


def get_max_tokens(mode: str) -> int:
    """Return the max-token budget for the given response mode."""
    return MAX_TOKENS_DETAILED if mode == "detailed" else MAX_TOKENS_CONCISE


def inject_context(user_message: str, context_block: str) -> str:
    """
    Append a context block to the user message so the LLM can reference it.
    """
    if not context_block.strip():
        return user_message
    return f"{user_message}\n\n---\n{context_block}"
