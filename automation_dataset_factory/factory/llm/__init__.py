"""LLM client module for interacting with language models.

Provides abstract and concrete implementations of LLM clients used for
workflow generation, paraphrasing, and other AI-assisted tasks within
the automation dataset factory.
"""

from .client import LLMClient, LocalLLMClient, MockLLMClient, ParaphraseHook
