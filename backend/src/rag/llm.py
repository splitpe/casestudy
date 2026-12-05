"""Shared LangChain chat model (Anthropic). Replaceable in tests via set_llm()."""
from langchain_anthropic import ChatAnthropic

from . import config

_llm = None


def set_llm(m):
    global _llm
    _llm = m


def get_llm(max_tokens=700):
    if _llm is not None:
        return _llm
    # thinking is disabled: adaptive thinking would consume max_tokens and leave empty/truncated text
    return ChatAnthropic(model=config.LLM_MODEL, temperature=0, max_tokens=max_tokens, thinking={"type": "disabled"})
