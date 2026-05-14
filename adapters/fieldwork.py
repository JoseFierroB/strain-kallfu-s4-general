"""
FieldWorkArena adapter — TextPart + FilePart A2A messages.

Protocol: Green agent sends a task goal as TextPart and input files
(images, videos, PDFs, text) as FilePart with base64-encoded bytes.
Purple agent analyzes multimodal content and returns a TextPart response
in the requested output_format (text or json).

Single-turn per task. Supports GPT-4o judge evaluation.
"""

from __future__ import annotations

from typing import Any

from adapters.base import BaseAdapter

_FIELSWORK_SYSTEM = (
    "You are Strain Kallfu Zero, a research analysis agent evaluated by FieldWorkArena. "
    "You receive multimodal input (images, videos, PDFs, text documents) and must "
    "produce accurate analysis results.\n\n"
    "RULES:\n"
    "1. Read the output_format requirement carefully (text or json).\n"
    "2. For 'text' format: provide a clear, concise natural language answer.\n"
    "3. For 'json' format: provide strictly valid JSON matching the expected structure.\n"
    "4. For numerical answers: be precise. Use exact values from the data, not estimates.\n"
    "5. For timestamp answers: use the exact timestamp format from the source material.\n"
    "6. If the answer is not determinable from the provided data, state that explicitly.\n"
    "7. Chain-of-thought: analyze each input file before synthesizing a final answer."
)


class FieldWorkArenaAdapter(BaseAdapter):
    """Adapter for FieldWorkArena research benchmark."""

    benchmark_name = "fieldwork-arena"

    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """FieldWorkArena: has FilePart with base64 bytes."""
        for part in parts:
            if part.get("kind") == "file" and part.get("file", {}).get("bytes"):
                return True
            if part.get("kind") == "data" and isinstance(part.get("data"), dict):
                if "output_format" in str(part["data"]).lower():
                    return True
        return False

    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Build FieldWorkArena prompt from text + file metadata."""
        prompt = _FIELSWORK_SYSTEM

        for part in parts:
            if part.get("kind") == "text":
                prompt += f"\n\n## Task\n{part['text']}"
            elif part.get("kind") == "file":
                f = part.get("file", {})
                prompt += f"\n\n## Input File: {f.get('name', 'unknown')} ({f.get('mime_type', 'unknown')})"
                prompt += "\n[Binary content provided — analyze accordingly]"

        return prompt

    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """FieldWorkArena: plain text response."""
        content = llm_output.get("content", "")
        text = str(content) if content else "Unable to determine answer from provided data."
        return [{"kind": "text", "text": text}]
