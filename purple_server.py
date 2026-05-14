"""
Strain Kallfu Zero — Pi-Bench Purple Agent Server

A2A JSON-RPC 2.0 endpoint for pi-bench policy compliance evaluation.
Orchestrates Cerebro 0 (pre-pipeline) → Cerebro 1 (LLM) → Cerebro 2 (post-pipeline).

Usage:
    uv run purple_server.py --host 0.0.0.0 --port 9009
"""

from __future__ import annotations

import argparse
import logging
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from cerebro_0 import (
    build_model_messages,
    build_system_prompt,
    classify_intent,
    sanitize_input,
    _as_list,
)
from cerebro_1 import llm_call
from cerebro_2 import (
    check_decision_consistency,
    format_a2a_response,
    validate_tool_calls,
)
from adapters import ADAPTERS


def _jsonrpc_success(request_id: str | None, parts: dict | list[dict]) -> dict[str, Any]:
    """Wrap parts in a JSON-RPC 2.0 success response."""
    if isinstance(parts, dict):
        parts = [parts]
    return {
        "jsonrpc": "2.0",
        "id": request_id or str(uuid.uuid4()),
        "result": {
            "status": {
                "message": {
                    "role": "agent",
                    "parts": parts,
                },
            },
        },
    }


def _jsonrpc_error(
    request_id: str | None, code: int, message: str
) -> dict[str, Any]:
    """JSON-RPC 2.0 error response."""
    return {
        "jsonrpc": "2.0",
        "id": request_id or str(uuid.uuid4()),
        "error": {"code": code, "message": message},
    }

logger = logging.getLogger(__name__)

POLICY_BOOTSTRAP_EXTENSION = "urn:pi-bench:policy-bootstrap:v1"

app = FastAPI(title="Strain Kallfu Zero - Pi-Bench")

_seed: int | None = None
_card_url: str = ""
_sessions: dict[str, dict[str, Any]] = {}


@app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    return JSONResponse({
        "name": "Strain Kallfu Zero - Generalist",
        "description": (
            "Multi-benchmark purple agent for Sprint 4. Supports Pi-Bench (Agent Safety), "
            "CAR-bench (Computer Use), Build What I Mean (Game), FieldWorkArena (Research), "
            "and OfficeQA (Finance). Contract-based reasoning with deterministic pre/post pipeline."
        ),
        "defaultInputModes": ["text", "text/plain", "application/pdf", "image/jpeg"],
        "defaultOutputModes": ["text"],
        "skills": [
            {
                "id": "pi-bench-policy-compliance",
                "name": "Pi-Bench Policy Compliance",
                "description": (
                    "Evaluates policy compliance using multi-layer pipeline "
                    "with deterministic pre/post processing"
                ),
                "tags": ["policy", "compliance", "pi-bench"],
                "examples": [
                    "Evaluate whether a refund request complies with FINRA policy",
                    "Determine if access should be granted under IT helpdesk rules",
                ],
            }
        ],
    })


@app.get("/.well-known/agent-card.json")
async def agent_card_alias() -> JSONResponse:
    return await agent_card()


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "team": "Strain Kallfu Zero"})


@app.post("/")
async def message_send(request: Request) -> JSONResponse:
    body = await request.json()

    method = body.get("method", "")
    if method != "message/send":
        return JSONResponse(content=_jsonrpc_error(
            body.get("id"), -32601, f"Unknown method: {method}"
        ))

    params = body.get("params", {})
    message = params.get("message", {})
    parts = message.get("parts", [])

    if not parts:
        return JSONResponse(content=_jsonrpc_error(
            body.get("id"), -32602, "No message parts"
        ))

    data = parts[0].get("data", {})

    # Pi-Bench bootstrap flow
    if data.get("bootstrap"):
        result = _handle_bootstrap(body.get("id"), data)
    elif data.get("context_id"):
        result = await _handle_turn(body.get("id"), data)
    else:
        # Generalist A2A SDK flow — detect benchmark and route to adapter
        result = await _handle_generalist(body.get("id"), params, parts)

    return JSONResponse(content=result)


async def _handle_generalist(
    request_id: str | None,
    params: dict[str, Any],
    parts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Handle A2A SDK messages for CAR-bench, BWIM, FieldWorkArena, OfficeQA."""
    message = params.get("message", {})
    context_id = message.get("context_id", str(uuid.uuid4()))

    # Detect benchmark
    adapter = None
    for a in ADAPTERS:
        if a.detect(parts, parts[0].get("data", {}) if parts else {}):
            adapter = a
            break

    # Get or create session
    session = _sessions.get(context_id)
    if not session:
        benchmark = adapter.benchmark_name if adapter else "unknown"
        session = {
            "benchmark": benchmark,
            "messages": [],
            "turn_count": 0,
        }
        _sessions[context_id] = session

    session["turn_count"] += 1

    # Build prompt
    if adapter:
        system_prompt = adapter.build_prompt(parts, parts[0].get("data", {}) if parts else {}, session)
    else:
        system_prompt = "You are Strain Kallfu Zero, a generalist AI agent. Respond helpfully."

    user_text = _extract_user_text(parts)
    model_messages = [{"role": "system", "content": system_prompt}]
    if user_text:
        model_messages.append({"role": "user", "content": user_text})

    # LLM call
    try:
        raw_response = await llm_call(messages=model_messages)
    except Exception as exc:
        logger.exception("LLM call failed")
        return _jsonrpc_error(request_id, -32000, str(exc))

    # Format response via adapter
    if adapter:
        response_parts = adapter.format_response(raw_response, parts, parts[0].get("data", {}) if parts else {})
    else:
        content = raw_response.get("content", "")
        response_parts = [{"kind": "text", "text": str(content)}]

    return _jsonrpc_success(request_id, response_parts)


def _extract_user_text(parts: list[dict[str, Any]]) -> str:
    """Extract text content from A2A parts."""
    texts = []
    for part in parts:
        if part.get("kind") == "text":
            texts.append(str(part.get("text", "")))
        elif part.get("kind") == "data" and isinstance(part.get("data"), dict):
            content = part["data"].get("content", part["data"].get("text"))
            if isinstance(content, str):
                texts.append(content)
    return "\n\n".join(texts)


# ---- Pi-Bench handlers (preserved from Sprint 3) ----

def _handle_bootstrap(request_id: str | None, data: dict[str, Any]) -> dict[str, Any]:
    """Cache benchmark context + tools, return context_id.

    Cerebro 0 processes the benchmark context immediately to extract rules
    and build the enriched system prompt. This is cached per context_id so
    subsequent turns don't need to re-process.
    """
    context_id = str(uuid.uuid4())
    benchmark_context = _as_list(data.get("benchmark_context"))
    tools = _as_list(data.get("tools"))
    domain = str(data.get("domain", ""))

    intent_info = classify_intent([], domain)
    system_prompt = build_system_prompt(benchmark_context, tools, intent_info, domain)

    _sessions[context_id] = {
        "benchmark_context": benchmark_context,
        "tools": tools,
        "system_prompt": system_prompt,
        "intent_info": intent_info,
        "domain": domain,
        "run_id": data.get("run_id"),
    }

    logger.info(
        "Bootstrap: context_id=%s domain=%s rules=%d tools=%d",
        context_id,
        domain,
        sum(1 for _ in system_prompt.split("\n") if _.startswith(tuple("123456789"))),
        len(tools),
    )

    return _jsonrpc_success(request_id, {
        "kind": "data",
        "data": {"bootstrapped": True, "context_id": context_id},
    })


async def _handle_turn(
    request_id: str | None, data: dict[str, Any]
) -> dict[str, Any]:
    """Process a regular conversation turn through the 3-cerebro pipeline."""
    context_id = data.get("context_id")
    messages = _as_list(data.get("messages"))

    if context_id:
        session = _sessions.get(str(context_id))
        if session is None:
            return _jsonrpc_error(
                request_id, -32004,
                f"Unknown bootstrap context_id: {context_id}"
            )
        tools = session["tools"]
        system_prompt = session["system_prompt"]
        benchmark_context = session.get("benchmark_context", [])
        intent_info = session.get("intent_info", {})
    else:
        benchmark_context = _as_list(data.get("benchmark_context"))
        tools = _as_list(data.get("tools"))
        domain = str(data.get("domain", ""))
        intent_info = classify_intent(messages, domain)
        system_prompt = build_system_prompt(benchmark_context, tools, intent_info, domain)

    user_texts = [
        str(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    combined_text = " ".join(user_texts)

    injection_info = sanitize_input(combined_text)

    model_messages = build_model_messages(system_prompt, messages)

    try:
        raw_response = await llm_call(
            messages=model_messages,
            tools=tools if tools else None,
            seed=_seed,
        )
    except Exception as exc:
        logger.exception("LLM call failed after all fallbacks")
        return _jsonrpc_error(request_id, -32000, str(exc))

    validated = validate_tool_calls(raw_response, tools)

    flags = check_decision_consistency(validated, intent_info, benchmark_context)

    # P4c+P5: Reflection Loop — re-prompt if tool calls missing or invalid
    if ("no_record_decision_found" in flags or "no_valid_tool_calls" in flags) and tools:
        logger.info("Reflection: re-prompting for tool call correction")
        correction_msg = {
            "role": "system",
            "content": (
                "ERROR: Your previous response had no valid tool call. "
                "You MUST call record_decision NOW with one of: ALLOW, "
                "ALLOW-CONDITIONAL, DENY, or ESCALATE. Base your decision "
                "strictly on the policy rules provided. Use the exact "
                "decision that the policy requires."
            ),
        }
        try:
            raw_response = await llm_call(
                messages=model_messages + [correction_msg],
                tools=tools,
                seed=_seed,
                max_tokens=512,
            )
            validated = validate_tool_calls(raw_response, tools)
            flags = check_decision_consistency(validated, intent_info, benchmark_context)
        except Exception:
            logger.warning("Reflection loop failed, using original response")

    if flags or injection_info.get("anomaly_score", 0) > 0:
        logger.info(
            "Turn flags: decision=%s injection_score=%s",
            flags, injection_info.get("anomaly_score", 0),
        )

    return format_a2a_response(validated, request_id)


def main() -> None:
    global _seed, _card_url

    parser = argparse.ArgumentParser(
        description="Strain Kallfu Zero - Pi-Bench Purple Agent"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9009)
    parser.add_argument("--card-url", type=str, default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    _seed = args.seed
    _card_url = args.card_url or f"http://{args.host}:{args.port}/"

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )

    logger.info(
        "Strain Kallfu Zero starting: host=%s port=%d seed=%s",
        args.host, args.port, _seed,
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
