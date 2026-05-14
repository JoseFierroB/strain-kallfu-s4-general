"""
Pi-Bench adapter — JSON-RPC 2.0 with bootstrap extension.

Reuses the existing Cerebro 0 prompt builder and bootstrap flow.
The main purple_server.py already handles Pi-Bench natively.
This adapter provides the interface for the unified detection system.
"""

from __future__ import annotations

from typing import Any

from adapters.base import BaseAdapter

POLICY_BOOTSTRAP_EXTENSION = "urn:pi-bench:policy-bootstrap:v1"


class PiBenchAdapter(BaseAdapter):
    """Adapter for Pi-Bench policy compliance benchmark."""

    benchmark_name = "pi-bench"

    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """Pi-Bench: bootstrap flag or context_id in data."""
        return bool(data.get("bootstrap") or data.get("context_id"))

    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Pi-Bench uses its own prompt builder from cerebro_0."""
        return session.get("system_prompt", "") if session else ""

    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Pi-Bench: A2A data parts with tool_calls or content."""
        if "tool_calls" in llm_output:
            return [{"kind": "data", "data": {"tool_calls": llm_output["tool_calls"]}}]
        return [{"kind": "data", "data": {"content": llm_output.get("content", "###STOP###")}}]
