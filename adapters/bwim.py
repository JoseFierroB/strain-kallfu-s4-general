"""
BWIM (Build What I Mean) adapter — Text-only A2A messages.

Protocol: Green agent sends text instructions in [TASK_DESCRIPTION][SPEAKER][START_STRUCTURE] format.
Purple agent responds with [BUILD] or [ASK] text strings.
Spatial reasoning: 9x9 grid, block placement in 3D coordinates.
"""

from __future__ import annotations

from typing import Any

from adapters.base import BaseAdapter

_BWIM_SYSTEM = (
    "You are Strain Kallfu Zero, a 3D block construction agent evaluated by Build What I Mean. "
    "The grid is 9x9 cells. Origin (0,0) = center. Valid x/z: -400,-300,-200,-100,0,100,200,300,400. "
    "Y starts at 50 (ground), each block adds 100. Valid Y: 50,150,250,350,450.\n\n"
    "You receive instructions from an Architect who may omit information. "
    "Some architects are rational (omit only inferable details), others are unreliable (omit randomly).\n\n"
    "RULES:\n"
    "1. If the instruction is complete (color + count + position all specified) → BUILD immediately.\n"
    "2. If color is missing → ASK for color (costs -5 points).\n"
    "3. If count is missing and NOT inferable from context → ASK for count (-5 points).\n"
    "4. If position is ambiguous → ASK for clarification.\n"
    "5. Respond with [BUILD];Color,x,y,z;Color,x,y,z;... or [ASK];your question.\n"
    "6. ALL blocks must be included (existing + new). NO spaces around semicolons.\n"
    "7. One question per round maximum.\n\n"
    "SCORING: Correct BUILD = +10. Incorrect BUILD = -10. ASK = -5."
)


class BWIMAdapter(BaseAdapter):
    """Adapter for Build What I Mean game benchmark."""

    benchmark_name = "bwim"

    def detect(self, parts: list[dict[str, Any]], data: dict[str, Any]) -> bool:
        """BWIM: text contains [TASK_DESCRIPTION] or [START_STRUCTURE]."""
        for part in parts:
            text = part.get("text", "") if part.get("kind") == "text" else ""
            if "[TASK_DESCRIPTION]" in text or "[START_STRUCTURE]" in text or "[SPEAKER]" in text:
                return True
            if data.get("content") and ("[TASK_DESCRIPTION]" in str(data["content"])):
                return True
        return False

    def build_prompt(
        self,
        parts: list[dict[str, Any]],
        data: dict[str, Any],
        session: dict[str, Any] | None,
    ) -> str:
        """Build BWIM prompt from text instruction."""
        instruction = ""
        for part in parts:
            if part.get("kind") == "text":
                instruction = str(part.get("text", ""))
                break
        if not instruction and isinstance(data, dict):
            instruction = str(data.get("content", data.get("text", "")))

        return f"{_BWIM_SYSTEM}\n\n## Current Instruction\n{instruction}"

    def format_response(
        self,
        llm_output: dict[str, Any],
        parts: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """BWIM: plain text response with [BUILD] or [ASK]."""
        content = llm_output.get("content", "")
        text = str(content) if content else "###STOP###"
        return [{"kind": "text", "text": text}]
