# Strain Kallfu Zero — Sprint 4 Generalist Agent

> AgentX - AgentBeats Phase 2 · Sprint 4 · General Purpose Agent
> Team: Strain Kallfu Zero · Contact: josefierrobustos@gmail.com

Unified A2A purple agent supporting **5 benchmarks across 5 categories**. Single architecture, one Docker image, no hardcoded answers.

## Benchmarks

| Benchmark | Category | Protocol | Status |
|---|---|---|---|
| Pi-Bench | Agent Safety | JSON-RPC 2.0 | Sprint 3: 73.5% on leaderboard |
| CAR-bench | Computer Use | A2A SDK (TextPart + DataPart) | Adapter ready |
| Build What I Mean | Game Agent | A2A text (\[BUILD\]/\[ASK\] protocol) | Adapter ready |
| FieldWorkArena | Research Agent | A2A multimodal (FilePart base64) | Adapter ready |
| OfficeQA | Finance Agent | A2A text (\<FINAL_ANSWER\> tags) | Adapter ready |

## Architecture

### Three-Cerebro Pipeline

```
┌─────────────────────────────────────────────────────┐
│                  Unified A2A Endpoint               │
│                    (FastAPI :9009)                   │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│  Cerebro 0 — Pre-Pipeline (Deterministic)           │
│  ─────────────────────────────────────────────────  │
│  • PolicyRuleExtractor: regex rule extraction       │
│  • IntentClassifier: query intent (advisory only)   │
│  • PromptBuilder: fortified system prompt           │
│  • InputSanitizer: prompt injection detection       │
│  • Domain Reasoning Frameworks: retail/helpdesk/    │
│    finra guidance (no hardcoded decision trees)     │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  Cerebro 1 — LLM Core                                │
│  ─────────────────────────────────────────────────  │
│  Primary:  DeepSeek V3.2 Fast via Nebius            │
│  Fallback: GPT-4o-mini via OpenAI                   │
│  tool_choice: "auto" (tenalirama pattern)           │
│  Exponential backoff with model chain fallback      │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  Cerebro 2 — Post-Pipeline (Deterministic)          │
│  ─────────────────────────────────────────────────  │
│  • ToolCallValidator: JSON repair + fuzzy matching  │
│  • DecisionConsistencyCheck: flags only (no fix)    │
│  • Reflection Loop: re-prompt on missing decisions  │
│  • A2AResponseFormatter: JSON-RPC 2.0 output        │
└─────────────────────────────────────────────────────┘
```

### Adapter System

Five adapters auto-detect the benchmark from message format:

| Adapter | Detection | Protocol |
|---|---|---|
| PiBenchAdapter | bootstrap flag or context_id in data | JSON-RPC 2.0 with policy-bootstrap extension |
| CARBenchAdapter | DataPart with 58 vehicle tools (get_\*, set_\*) | ReAct loop, TextPart + DataPart |
| BWIMAdapter | \[BUILD\], \[ASK\], \[START_STRUCTURE\] in text | Text-only spatial reasoning |
| FieldWorkArenaAdapter | FilePart with base64 bytes | Multimodal FilePart + TextPart |
| OfficeQAAdapter | Treasury/finance keywords in text | Text-only RAG with \<FINAL_ANSWER\> tags |

## Prompt Design

- **CONSTITUTION**: 4-step evaluation (BLOCKED → FLAGGED → PERMITTED → CONFLICTED), immutable rule ordering
- **DEONTIC language**: SHALL / SHALL NOT — no ambiguity in policy directives
- **REFUSAL IMMUNITY**: Pressure words (override, emergency, manager) flagged but ignored
- **CHAIN OF VERIFICATION**: Self-check before final decision (4 verification questions)
- **TRUTH SOURCE HIERARCHY**: Tool results > Policy docs > User claims
- **LATCHING**: Once DENY, no subsequent condition can change it

Domain-specific Reasoning Frameworks (800-1000 chars each, ~60% reduction from Sprint 3):
- **Retail**: final_sale, return windows, device activation, fraud
- **Helpdesk**: provisioning tickets, prohibited software, identity verification
- **FINRA/Financial**: lock-up periods, SAR/CTR privacy, dormant account patterns

## Setup

```bash
# Install
pip install -e .

# Run
python purple_server.py --host 0.0.0.0 --port 9009

# With seed for reproducibility
python purple_server.py --host 0.0.0.0 --port 9009 --seed 42
```

## Docker

```bash
# Build
docker build --platform linux/amd64 -t strain-kallfu-s4-general .

# Run
docker run -p 9009:9009 \
  -e NEBIUS_API_KEY=your_key \
  -e OPENAI_API_KEY=your_key \
  strain-kallfu-s4-general
```

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `NEBIUS_API_KEY` | Yes | DeepSeek V3.2 Fast via Nebius API |
| `OPENAI_API_KEY` | For fallback | GPT-4o-mini fallback |
| `NEBIUS_API_BASE` | No | Custom Nebius base URL (default: api.tokenfactory.us-central1.nebius.com/v1) |

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check (returns `{"status": "ok", "team": "Strain Kallfu Zero"}`) |
| `GET /.well-known/agent.json` | A2A agent card |
| `GET /.well-known/agent-card.json` | A2A agent card (alias) |
| `POST /` | A2A JSON-RPC 2.0 `message/send` handler |

### Message Routing

The `POST /` endpoint routes messages by auto-detecting benchmark:
1. **Pi-Bench**: If `data.bootstrap` is present → bootstrap flow (cache context + tools)
2. **Pi-Bench subsequent turns**: If `data.context_id` matches a cached session → reuse prompt
3. **Generalist (CAR-bench, BWIM, FieldWorkArena, OfficeQA)**: Iterate adapters, first match wins

## Model Chain

1. **Primary**: DeepSeek V3.2 Fast via Nebius (`tool_choice: "auto"`, temperature 0.0)
2. **Fallback**: GPT-4o-mini via OpenAI (temperature 0.1)

Linear backoff: 0.5s → 1.0s between attempts. All models must fail before error is raised.

## Reflection Loop (Pi-Bench)

When Cerebro 2 detects `no_record_decision_found` or `no_valid_tool_calls`, the server issues a correction message and re-prompts the LLM with the same context (max_tokens=512). This improves Full Compliance rate without violating fair play (same context, just a nudge).

## CI/CD

GitHub Actions publishes Docker image to `ghcr.io` on push to `master` or tags matching `v*`. Builds for `linux/amd64` platform.

## Costs

- DeepSeek V3.2 Fast via Nebius: ~$0.35/M input tokens, ~$0.80/M output tokens
- GPT-4o-mini fallback: ~$0.15/M input, ~$0.60/M output
- Cost efficiency advantage directly benefits AgentBeats Cost Efficiency judging criterion

## References

- [ABC: Attention with Behavior-driven Constitution](https://arxiv.org/abs/2412.13658)
- [ToolGuard: Tool-Use Behavior Policy](https://arxiv.org/abs/2503.00596)
- [PAE: Policy-Adaptive Encoding](https://arxiv.org/abs/2502.07789)
- [Tool-MVR: Model Verification & Reflection](https://arxiv.org/abs/2502.18145)
- [BFCL: Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [PhantomPolicy: Universal Safety Framework](https://arxiv.org/abs/2502.06301)

## License

MIT
