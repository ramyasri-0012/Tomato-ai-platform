"""Tomato AI Control Plane & Admin UI (teams, keys, budgets, policies, prompts, evals, observability)."""

from pathlib import Path
from typing import Any, Optional

try:
    import httpx
except ImportError:
    import httpx2 as httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent.orders_db import orders_db
from agent.refund_agent import RefundResolutionAgent
from control_plane.eval_runner import launch_eval_background
from gateway.app import app as gateway_app
from gateway.cache import semantic_cache
from gateway.router import circuit_breakers, normalize_policy
from shared.config import MODEL_CATALOG, PROVIDERS, settings
from shared.db import db

app = FastAPI(title="Tomato AI Control Plane", version="1.0.0")

STATIC_DIR = Path(__file__).parent / "static"


class CreateTeamBody(BaseModel):
    name: str
    routing_policy: str = "cheapest"
    rpm: int = 60
    budget_inr: Optional[float] = None
    budget_tokens: Optional[int] = None
    blocked_topics: list[str] = Field(default_factory=list)
    ab_config: Optional[dict[str, Any]] = None
    shadow_config: Optional[dict[str, Any]] = None


class UpdateTeamBody(BaseModel):
    name: Optional[str] = None
    routing_policy: Optional[str] = None
    budget_inr: Optional[float] = None
    budget_tokens: Optional[int] = None
    blocked_topics: Optional[list[str]] = None
    ab_config: Optional[dict[str, Any]] = None
    shadow_config: Optional[dict[str, Any]] = None


class CreateKeyBody(BaseModel):
    label: str = "service-key"
    rpm: int = 60


class CreatePromptBody(BaseModel):
    name: str
    template: str
    system_prompt: str = ""
    variables: list[str] = Field(default_factory=list)
    description: str = ""
    promote: bool = False


class PromotePromptBody(BaseModel):
    version: int


class CreateDatasetBody(BaseModel):
    name: str
    description: str = ""
    cases: list[dict[str, Any]]


class CreateEvalRunBody(BaseModel):
    dataset_id: str
    prompt_id: str
    versions: list[int] = Field(default_factory=lambda: [1, 2])
    models: list[str] = Field(default_factory=lambda: ["gpt-4o-mini", "gemini-2.5-flash"])


@app.get("/", response_class=HTMLResponse)
async def admin_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Tomato AI Control Plane</h1><p>Admin UI not found.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


# ---- Teams & Keys ----

@app.get("/api/teams")
async def list_teams():
    return {"teams": db.list_teams()}


@app.post("/api/teams")
async def create_team(body: CreateTeamBody):
    return db.create_team_with_key(
        name=body.name,
        routing_policy=normalize_policy(body.routing_policy),
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        budget_tokens=body.budget_tokens,
        blocked_topics=body.blocked_topics,
        ab_config=body.ab_config,
        shadow_config=body.shadow_config,
    )


@app.patch("/api/teams/{team_id}")
async def update_team(team_id: str, body: UpdateTeamBody):
    updates = body.model_dump(exclude_none=True)
    if "routing_policy" in updates:
        updates["routing_policy"] = normalize_policy(updates["routing_policy"])
    res = db.update_team(team_id, updates)
    if not res:
        raise HTTPException(status_code=404, detail="Team not found or no updates provided")
    return res


@app.post("/api/teams/{team_id}/keys")
async def add_team_key(team_id: str, body: CreateKeyBody):
    return db.create_api_key(team_id, label=body.label, rpm=body.rpm)


# ---- Prompt Registry ----

@app.get("/api/prompts")
async def list_prompts():
    return {"prompts": db.list_prompts()}


@app.post("/api/prompts")
async def create_prompt(body: CreatePromptBody):
    return db.create_or_add_prompt_version(
        name=body.name,
        template=body.template,
        system_prompt=body.system_prompt,
        variables=body.variables,
        description=body.description,
        promote=body.promote,
    )


@app.post("/api/prompts/{prompt_id}/promote")
async def promote_prompt(prompt_id: str, body: PromotePromptBody):
    ok = db.promote_prompt_version(prompt_id, body.version)
    if not ok:
        raise HTTPException(status_code=404, detail="Prompt or version not found")
    return {"prompt_id": prompt_id, "active_version": body.version, "status": "promoted"}


# ---- Evals ----

@app.get("/api/evals/datasets")
async def list_datasets():
    return {"datasets": db.list_eval_datasets()}


@app.post("/api/evals/datasets")
async def create_dataset(body: CreateDatasetBody):
    return db.create_eval_dataset(body.name, body.cases, body.description)


@app.get("/api/evals/runs")
async def list_eval_runs():
    return {"runs": db.list_eval_runs()}


@app.post("/api/evals/runs")
async def start_eval_run(body: CreateEvalRunBody):
    run = db.create_eval_run(body.dataset_id, body.prompt_id, body.versions, body.models)
    launch_eval_background(run["id"])
    return run


@app.get("/api/evals/runs/{run_id}")
async def get_eval_run(run_id: str):
    run = db.get_eval_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return run


# ---- Observability & Catalog ----

@app.get("/api/observability/summary")
async def observability_summary(since_hours: Optional[float] = None):
    import time
    since_ts = (time.time() - since_hours * 3600) if since_hours else None
    return db.get_observability_summary(since_ts=since_ts)


@app.get("/api/observability/traces")
async def observability_traces(team_id: Optional[str] = None, limit: int = 100):
    return {"traces": db.list_traces(team_id=team_id, limit=limit)}


@app.get("/api/observability/shadow")
async def observability_shadow():
    return db.get_shadow_report()


@app.get("/api/observability/health")
async def observability_health():
    return {
        "providers": PROVIDERS,
        "models": [m.__dict__ for m in MODEL_CATALOG],
        "circuit_breakers": circuit_breakers.snapshot(),
        "cache": semantic_cache.stats(),
    }


# ---- Playground, Reference Agent & Demo Seed ----

class PlaygroundChatBody(BaseModel):
    team_id: Optional[str] = None
    api_key: Optional[str] = None
    model: str = "auto"
    message: str
    chaos_provider: Optional[str] = None
    no_cache: bool = False
    prompt_id: Optional[str] = None


class PlaygroundAgentBody(BaseModel):
    team_id: Optional[str] = None
    api_key: Optional[str] = None
    message: str
    model: str = "auto"


def _resolve_playground_key(team_id: Optional[str], api_key: Optional[str]) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    with db.conn() as c:
        if team_id:
            row = c.execute(
                "SELECT key_value FROM api_keys WHERE team_id = ? AND is_active = 1 LIMIT 1",
                (team_id,),
            ).fetchone()
        else:
            row = c.execute("SELECT key_value FROM api_keys WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
    if row:
        return row["key_value"]
    created = db.create_team_with_key(name="playground-team", routing_policy="cheapest", rpm=120)
    return created["api_key"]


@app.post("/api/playground/chat")
async def playground_chat(body: PlaygroundChatBody):
    key = _resolve_playground_key(body.team_id, body.api_key)
    headers: dict[str, str] = {"Authorization": f"Bearer {key}"}
    if body.chaos_provider:
        headers["X-Tomato-Chaos"] = f"fail-provider={body.chaos_provider}"
    if body.no_cache:
        headers["X-Tomato-No-Cache"] = "true"
    if body.prompt_id:
        headers["X-Tomato-Prompt-Id"] = body.prompt_id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app), base_url="http://gateway", timeout=30.0) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": body.model, "messages": [{"role": "user", "content": body.message}]},
        )
    tomato_headers = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-tomato-")}
    try:
        data = resp.json()
    except Exception:
        data = {"raw": resp.text}
    return {"status_code": resp.status_code, "headers": tomato_headers, "body": data}


@app.post("/api/playground/agent")
async def playground_agent(body: PlaygroundAgentBody):
    key = _resolve_playground_key(body.team_id, body.api_key)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app), base_url="http://gateway", timeout=30.0) as client:
        agent = RefundResolutionAgent("http://gateway", key, db_store=orders_db, http_client=client)
        result = await agent.resolve(body.message, model=body.model)
    return {"result": result, "orders": list(orders_db.orders.values())}


@app.get("/api/orders")
async def list_orders():
    return {"orders": list(orders_db.orders.values())}


@app.post("/api/demo/seed")
async def seed_demo_data():
    # 1. Ensure demo team with A/B + Shadow exists
    teams = db.list_teams()
    demo_team = next((t for t in teams if t["name"] == "refund-ops"), None)
    if not demo_team:
        demo_team = db.create_team_with_key(
            name="refund-ops",
            routing_policy="cheapest",
            rpm=120,
            budget_inr=250.0,
            blocked_topics=["crypto", "gambling"],
            ab_config={
                "variants": [
                    {"name": "A", "model": "gpt-4o-mini", "weight": 0.5},
                    {"name": "B", "model": "gemini-2.5-flash", "weight": 0.5},
                ]
            },
            shadow_config={"sample_rate": 0.5, "candidate_model": "claude-3-5-haiku"},
        )

    # 2. Ensure sample prompts v1 and v2 exist
    prompts = db.list_prompts()
    refund_prompt = next((p for p in prompts if p["name"] == "refund-helper"), None)
    if not refund_prompt:
        p1 = db.create_or_add_prompt_version(
            name="refund-helper",
            system_prompt="You are Tomato's customer support assistant.",
            template="Check refund eligibility for {{order_id}}.",
            variables=["order_id"],
            description="Customer refund resolution prompt",
        )
        db.create_or_add_prompt_version(
            name="refund-helper",
            system_prompt="You are Tomato's empathetic refund resolution specialist.",
            template="Verify order {{order_id}} and explain the refund status clearly.",
            variables=["order_id"],
            promote=True,
        )
        prompt_id = p1["prompt_id"]
    else:
        prompt_id = refund_prompt["id"]

    # 3. Ensure sample eval dataset & run exist
    datasets = db.list_eval_datasets()
    ds = next((d for d in datasets if d["name"] == "refund-eval-ds"), None)
    if not ds:
        ds = db.create_eval_dataset(
            name="refund-eval-ds",
            description="Standard refund resolution test cases",
            cases=[
                {"input": "Order ORD-1001 arrived cold", "variables": {"order_id": "ORD-1001"}, "expected_keywords": ["ORD-1001"]},
                {"input": "Order ORD-1002 missing item", "variables": {"order_id": "ORD-1002"}, "expected_keywords": ["ORD-1002"]},
            ],
        )

    runs = db.list_eval_runs()
    if not runs:
        run = db.create_eval_run(ds["id"], prompt_id, [1, 2], ["gpt-4o-mini", "gemini-2.5-flash"])
        launch_eval_background(run["id"])

    return {"status": "seeded", "team_id": demo_team.get("team_id") or demo_team.get("id"), "prompt_id": prompt_id, "dataset_id": ds["id"]}
