# Tomato AI Platform

Internal LLM Gateway, Control Plane, Eval Runner, Async Observability Pipeline, and Reference Agent for Tomato's 40 product teams.

## Architecture

```
                         ┌───────────────────────────┐
  Client / Agent ───────▶│  Gateway (Data Plane)     │  Port 8000
  POST /v1/chat/         │  - Auth & RPM Limiter     │
  completions            │  - Budget Enforcer (₹/tok)│
                         │  - Guardrails (PII/Topic) │
                         │  - Semantic Cache         │
                         │  - Router & Circuit Brkr  │
                         │  - Multi-Provider Adapter │
                         └──────┬─────────────┬──────┘
                                │             │ publish_nowait()
                                ▼             ▼
                    LLM Providers      Async Event Queue
                 (OpenAI, Anthropic,   (Non-blocking hot path)
                      Gemini)                 │
                                              ▼
                         ┌───────────────────────────┐
                         │  Trace & Shadow Worker    │
                         │  - PII Redaction on Logs  │
                         │  - Shadow Traffic Runner  │
                         └──────────────┬────────────┘
                                        ▼
  Admin / Engineers ────▶┌───────────────────────────┐
  Port 8001              │  Control Plane & Admin UI │
                         │  - Teams, Keys, Budgets   │
                         │  - Prompt Registry (v1/v2)│
                         │  - Background Eval Runner │
                         │  - p50/p95 & Spend Dash   │
                         └──────────────┬────────────┘
                                        ▲
  AI Assistants ────────▶┌──────────────┴────────────┐
  (stdio JSON-RPC)       │  MCP Server (Bonus)       │
                         └───────────────────────────┘
```

## Quickstart

### 1. Local Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/run_all.py
````
- **Control Plane & Admin UI:** `http://localhost:8001`

By default, `PROVIDER_MODE=auto` uses real provider APIs whenever `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` is set in `.env`, and falls back to the deterministic local provider simulator otherwise (or set `PROVIDER_MODE=mock` / `PROVIDER_MODE=real`).

### 2. Docker Compose

```bash
docker compose up --build
```

### 3. Vercel

Live deployment: https://tomato-ai-platform-rho.vercel.app

Sign in to Vercel, then deploy this FastAPI project to production:

```bash
vercel deploy --prod
```

The Vercel entrypoint combines the Control Plane and Gateway into one function.
SQLite is stored in the function's temporary directory, so data is not durable
across cold starts. The Control Plane has no authentication; anyone with a
public deployment URL can access its admin features. Use a persistent database
and add authentication before using this deployment for real data.

### 4. Run Tests & Reference Agent

```bash
# Run the full integration test suite (M1-M8, G1-G3, Chaos, Bonus)
python tests/test_platform.py

# Run the G2 50-concurrent-stream load test
python scripts/load_test.py
```

## Required Contract & Eval Test Hooks

Controlled by `ENABLE_EVAL_HOOKS=true` (enabled by default):

- `POST /v1/chat/completions` — OpenAI-compatible chat completions (`stream: true`, `tools`, `response_format` JSON schema). Auth via `Authorization: Bearer <api_key>`.
  - Unknown model names (e.g. `"model": "auto"`) route according to the team's configured `routing_policy` (`cheapest`, `fastest`, `best_quality`).
  - Chaos header `X-Tomato-Chaos: fail-provider=<name>` forces `<name>` to fail for that request so fallback behavior can be tested deterministically.
- `POST /api/eval/team` — Optional `{"rpm", "budget_inr", "blocked_topics"}`. Creates a team + API key and returns `{"api_key", "team_id", "rpm"}`.
- `GET /api/eval/providers` — Returns `{"providers": ["openai", "anthropic", "gemini"]}`.

## Capabilities Implemented

- **M1 Gateway:** OpenAI-compatible `/v1/chat/completions` with SSE streaming and tool calling across OpenAI, Anthropic, and Gemini. Per-team API keys (`tmt-...`).
- **M2 Routing & Resilience:** `cheapest`, `fastest`, and `best_quality` policies; automatic fallback on `429`, `5xx`, timeouts, and `X-Tomato-Chaos`; exponential backoff retries; per-provider circuit breaker (`CLOSED` → `OPEN` → `HALF_OPEN`).
- **M3 Budgets & Rate Limits:** Sliding-window per-key RPM limiter and per-team INR (`₹`) + token budgets returning `429` with `Retry-After` and accurate usage accounting.
- **M4 Semantic Cache:** Per-team isolated embedding cache with configurable cosine similarity threshold (`CACHE_SIMILARITY_THRESHOLD`) and TTL (`CACHE_TTL_SECONDS`), plus hit-rate tracking.
- **M5 Guardrails:** Regex PII redaction (phone, email, Aadhaar, PAN) before provider calls and in persisted trace previews; blocked-topic enforcement (`400`); JSON-schema validation with 1 automatic repair retry.
- **M6 Prompt Registry & Evals:** Versioned prompts with `{{variable}}` interpolation, zero-deploy version promotion (`POST /api/prompts/{id}/promote`), eval datasets, and background eval runs comparing prompt versions across models on accuracy, latency, and cost.
- **M7 Observability:** Non-blocking async trace pipeline (`publish_nowait` → background worker → SQLite WAL) and Admin UI dashboard showing `p50`/`p95` latency, error rate, cache hit rate, circuit breaker states, and spend by team.
- **M8 Reference Agent:** `agent/refund_agent.py` + `agent/orders_db.py` implementing a tool-calling Tomato refund-resolution agent (`lookup_order`, `issue_refund`) routed exclusively through `/v1/chat/completions`.
- **G1–G3:** Admin UI (`control_plane/static/index.html`), 50-stream load test (`scripts/load_test.py`), and shadow traffic sampling with latency/cost/similarity comparison (`GET /api/observability/shadow`).
- **Bonus:**
  - **MCP Server (`mcp_server/server.py`):** JSON-RPC 2.0 stdio server exposing `get_top_spending_teams`, `get_observability_summary`, `list_recent_traces`, and `list_prompts`.
  - **A/B Routing:** Weighted traffic splitting across candidate models per team (`ab_config`).
  - **Hindi PII Detection:** Devanagari digit phone/Aadhaar patterns and Hindi context keywords (`आधार`, `पैन`, `फ़ोन`, `मोबाइल`).

## G2 Load Test Results (50 Concurrent Streams)

Measured via `python scripts/load_test.py` (50 concurrent `stream=True` requests against `gateway.app` with cache bypassed):

| Metric | Measured Value | Target |
|---|---|---|
| Concurrency | 50 streams | 50 |
| Wall Time (all 50 streams) | 144.14 ms | — |
| **Gateway Overhead p50** | **0.06 ms** | — |
| **Gateway Overhead p95** | **0.11 ms** | **< 50 ms** |
| Total Stream Latency p50 | 108.67 ms | — |
| Total Stream Latency p95 | 113.40 ms | — |

## Architecture Deep-Dive (Walkthrough Notes)

### 1. Where does the hot path end?
The hot path ends as soon as the gateway finishes **auth, rate-limit/budget check, guardrails, cache lookup, and upstream provider dispatch** and returns the `JSONResponse` or `StreamingResponse` to the caller.
- Trace persistence (`_publish_trace`) and shadow-traffic evaluation (`_maybe_schedule_shadow`) use `trace_queue.publish_nowait(...)`, which performs a non-blocking `put_nowait` onto the in-memory `asyncio.Queue` and returns immediately.
- Background workers (`gateway/trace_worker.py`) drain the queue asynchronously to redact log previews, write to SQLite, and execute shadow calls without adding latency to user responses.

### 2. How does the circuit breaker open and close?
Implemented in `gateway/router.py` (`CircuitBreakerRegistry`):
- **CLOSED:** Requests pass through normally. Each transient failure (`429`, `5xx`, timeout, or connection error after retries) increments `failures`.
- **OPEN:** Once `failures >= CB_FAILURE_THRESHOLD` (default `3`), the breaker trips to `OPEN` and records `opened_at`. Subsequent requests immediately skip that provider without waiting on timeouts.
- **HALF_OPEN:** After `CB_RECOVERY_TIMEOUT_SECONDS` (default `30s`) elapses, `allow_request()` transitions the breaker to `HALF_OPEN` and allows a probe request through. If it succeeds, `record_success()` resets `failures = 0` and returns the breaker to `CLOSED`; if it fails, it immediately re-opens.

### 3. How do we stop the semantic cache from serving a wrong answer?
Implemented in `gateway/cache.py` (`SemanticCache`):
- **Strict per-team isolation:** Cache buckets are keyed by `team_id`, so one team can never read another team's cached responses.
- **Context-aware namespacing:** `build_namespace()` hashes `(model, routing_policy, system_prompt, response_format)` so changing a system prompt, model, or JSON schema never matches an old entry.
- **Stateful & high-temp bypass:** `is_cacheable()` disables caching whenever `tools` are present, any message has `role == "tool"`, or `temperature > 0.7`.
- **Pre-cache PII redaction & TTL:** PII is redacted before cache lookup/storage, entries expire after `CACHE_TTL_SECONDS`, and `X-Tomato-No-Cache: true` forces a bypass.

### 4. What breaks first at 10x traffic?
1. **Single-process SQLite & global write lock (`shared/db.py`):** SQLite WAL handles concurrent reads well, but `record_usage` on every request and `insert_trace` from the worker contend on `_LOCK` and a single disk writer. At 10x traffic, migrating the control plane to **Postgres**, rate limits/budgets to **Redis**, and traces to **ClickHouse** eliminates write-lock contention.
2. **In-process queue & cache (`shared/queue.py`, `gateway/cache.py`):** Moving from a single-node `asyncio.Queue` and in-memory NumPy vector scan to **Redis Streams** + **pgvector/Qdrant** allows horizontal scaling across multiple gateway replicas.
3. **Single Python event loop for CPU-bound tasks:** Regex PII scanning and embedding generation run synchronously on the event loop; offloading them or scaling out stateless gateway workers behind a load balancer prevents event-loop saturation.
