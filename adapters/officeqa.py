"""
OfficeQA adapter — TextPart-only A2A messages.

Protocol: Green agent sends a single question as TextPart.
Purple agent must respond with <FINAL_ANSWER>value</FINAL_ANSWER> tags.
246 questions over 697 U.S. Treasury Bulletin PDFs (1939-2025).
5-minute timeout per question. Scoring: exact match, tolerance 0.0.

Winning approach: BM25 retrieval + structured answering.
"""

from __future__ import annotations

from typing import Any

from adapters.base import BaseAdapter

_OFFICEQA_SYSTEM = (
    "You are Strain Kallfu Zero, a financial research agent evaluated by OfficeQA. "
    "You answer questions about U.S. Treasury Bulletin documents (1939-2025) "
    "using retrieval-augmented generation.\n\n"
    "RULES:\n"
    "1. Your response MUST contain <FINAL_ANSWER>value</FINAL_ANSWER> tags.\n"
    "2. The answer must be a single value (number, text, or list). No hedging.\n"
    "3. Numbers: use exact precision from the source. Preserve original units.\n"
    "4. Percentages: include % sign if the source uses it.\n"
    "5. Lists: format as comma-separated values in brackets if required.\n"
    "6. If the question asks for 'in millions', the answer should NOT include "
    "the word 'millions' unless the ground truth explicitly expects it.\n"
    "7. Use available tools (web_search, python) to find and compute the answer.\n"
    "8. Maximum 5 tool calls per question. Maximum 16000 tokens per response.\n"
    "9. You may include <REASONING> tags for your thought process (not scored).\n\n"
    "CRITICAL: The answer in FINAL_ANSWER must be the final computed value, "
    "properly formatted. Fuzzy matching is used for scoring."
)


def _extract_question(parts: list[dict[str, Any]], data: dict[str, Any]) -> str:
    """Extract the question text from parts."""
    for part in parts:
        if part.get("kind") == "text":
            return str(part.get("text", ""))
    if isinstance(data, dict):
        return str(data.get("content", data.get("text", "")))
    return ""


class OfficeQAAdapter(BaseAdapter):
    """Adapter for OfficeQA finance benchmark."""

    benchmark_name = "officeqa"

    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """OfficeQA: text-only, question about treasury/financial data."""
        text = _extract_question(parts, data).lower()
        keywords = [
            "treasury", "bulletin", "debt", "bond", "securities",
            "fiscal", "revenue", "outlay", "deficit", "maturity",
            "bill", "note", "issue", "redemption",
        ]
        return any(kw in text for kw in keywords)

    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Build OfficeQA prompt with question."""
        question = _extract_question(parts, data)
        return f"{_OFFICEQA_SYSTEM}\n\n## Question\n{question}"

    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """OfficeQA: response must have FINAL_ANSWER tags."""
        content = llm_output.get("content", "")

        # Ensure FINAL_ANSWER tags exist
        if "<FINAL_ANSWER>" not in str(content):
            content = f"<REASONING>Analysis completed.</REASONING>\n<FINAL_ANSWER>{content}</FINAL_ANSWER>"

        return [{"kind": "text", "text": str(content)}]
