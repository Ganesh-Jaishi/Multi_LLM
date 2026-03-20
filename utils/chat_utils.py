"""
utils/chat_utils.py — Conversation history helpers.
"""

from typing import List, Dict


def build_messages(
    system_prompt:   str,
    history:         List[Dict],
    user_message:    str,
) -> List[Dict]:
    """
    Assemble the OpenAI-style messages list for an LLM call.

    Args:
        system_prompt : The system instruction string.
        history       : List of {"role": ..., "content": ...} past turns.
        user_message  : The current (possibly context-injected) user message.

    Returns:
        Full messages list ready for LLM.chat().
    """
    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": user_message})
    return messages


def trim_history(history: List[Dict], max_turns: int = 10) -> List[Dict]:
    """
    Keep only the most recent `max_turns` exchange pairs to avoid
    hitting context-window limits.
    """
    # Each turn = 1 user + 1 assistant message → 2 items
    max_items = max_turns * 2
    if len(history) > max_items:
        return history[-max_items:]
    return history
