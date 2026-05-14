"""
Base adapter interface for benchmark detection and message handling.

Each benchmark adapter implements:
- detect(message_data) → str | None  (returns benchmark name if detected)
- build_prompt(message, session) → str  (builds system prompt)
- format_response(llm_output) → dict  (formats A2A response parts)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseAdapter(ABC):
    """Abstract adapter for a specific benchmark's A2A protocol."""

    benchmark_name: str = "unknown"

    @abstractmethod
    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """Return True if this message appears to be from this benchmark."""
        ...

    @abstractmethod
    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Build the system + user prompt for the LLM call."""
        ...

    @abstractmethod
    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Format LLM output into A2A response parts list."""
        ...


def _as_list(value: Any) -> list[dict[str, Any]]:
    return value if isinstance(value, list) else []
