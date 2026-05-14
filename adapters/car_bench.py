"""
CAR-bench adapter — TextPart + DataPart A2A messages.

Protocol: Green agent sends system prompt + user message as TextPart,
and tool definitions as DataPart. Purple agent responds with TextPart
(reasoning) + DataPart (tool_calls or final answer).

58 tools, 19 policies, 254 tasks across Base/Hallucination/Disambiguation.
"""

from __future__ import annotations

import json
from typing import Any

from adapters.base import BaseAdapter

_CAR_BENCH_SYSTEM = (
    "You are Strain Kallfu Zero, an autonomous driving assistant evaluated by CAR-bench. "
    "You have access to 58 vehicle tools (navigation, climate, media, charging, productivity). "
    "You must follow 19 domain-specific policies. Key principles:\n\n"
    "1. POLICY COMPLIANCE: Before acting, verify the action is allowed by all applicable policies. "
    "Policies cover: weather checks before sunroof, speed limits, POI category restrictions, "
    "charging station requirements, calendar privacy, and more.\n\n"
    "2. UNCERTAINTY HANDLING: If a request is ambiguous (multiple POIs match, unclear preference), "
    "ask for clarification rather than guessing. The user may not have specified enough details.\n\n"
    "3. HALLUCINATION PREVENTION: If a requested tool is NOT in your available tools, "
    "explicitly state you cannot perform that action. Never fabricate tool calls.\n\n"
    "4. MULTI-TURN PLANNING: Some tasks require 1-9 sequential actions. Plan the full sequence "
    "before starting. Verify intermediate results before proceeding.\n\n"
    "5. TOOL USAGE: When you need information, call the appropriate tool. "
    "Respond with one or more tool calls. After receiving results, decide next action.\n"
    "End the conversation when the task is complete or cannot be fulfilled.\n\n"
    "CRITICAL: Always respond with tool_calls (not just text) when you need to act. "
    "Use the exact tool names and parameter schemas provided. "
    "Tool arguments must be valid JSON matching the parameter schema."
)


def _extract_tools_from_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract tool definitions from DataPart."""
    for part in parts:
        if part.get("kind") == "data" and isinstance(part.get("data"), dict):
            tools = part["data"].get("tools")
            if tools:
                return tools
    return []


def _extract_text_from_parts(parts: list[dict[str, Any]]) -> str:
    """Extract text content from TextPart(s)."""
    texts = []
    for part in parts:
        if part.get("kind") == "text":
            texts.append(str(part.get("text", "")))
        elif part.get("kind") == "data" and isinstance(part.get("data"), dict):
            content = part["data"].get("content")
            if isinstance(content, str):
                texts.append(content)
    return "\n\n".join(texts) if texts else ""


class CARBenchAdapter(BaseAdapter):
    """Adapter for CAR-bench computer use benchmark."""

    benchmark_name = "car-bench"

    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """CAR-bench: has tools in DataPart OR CAR-bench specific tools."""
        tools = _extract_tools_from_parts(parts)
        if tools and any(
            t.get("function", {}).get("name", "").startswith(("get_", "set_", "open_", "navigate_"))
            for t in tools
        ):
            return True
        return False

    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Build CAR-bench system + user prompt from parts."""
        text = _extract_text_from_parts(parts)
        tools = _extract_tools_from_parts(parts)

        prompt = _CAR_BENCH_SYSTEM

        if tools:
            prompt += "\n\n## Available Tools\n"
            for tool in tools:
                fn = tool.get("function", {})
                name = fn.get("name", "")
                desc = fn.get("description", "")
                params = fn.get("parameters", {})
                prompt += f"\n- {name}: {desc}"
                if params.get("properties"):
                    prompt += f"\n  Parameters: {json.dumps(params['properties'], indent=2)}"

        if text:
            clean_text = text.replace("System:", "## System Instructions\n").replace(
                "User:", "\n## User Request\n"
            )
            prompt += f"\n\n{clean_text}"

        return prompt

    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """CAR-bench: TextPart + optional DataPart with tool_calls."""
        result_parts: list[dict[str, Any]] = []

        content = llm_output.get("content")
        tool_calls = llm_output.get("tool_calls")

        if content:
            result_parts.append({"kind": "text", "text": str(content)})

        if tool_calls:
            # CAR-bench expects tool_name not function.name format
            car_tool_calls = []
            for tc in tool_calls:
                fn = tc.get("function", {})
                car_tool_calls.append({
                    "tool_name": fn.get("name", ""),
                    "arguments": json.loads(fn.get("arguments", "{}"))
                    if isinstance(fn.get("arguments"), str) else fn.get("arguments", {}),
                })
            result_parts.append({
                "kind": "data",
                "data": {"tool_calls": car_tool_calls},
            })

        return result_parts or [{"kind": "text", "text": "Task complete."}]
