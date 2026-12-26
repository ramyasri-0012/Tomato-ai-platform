"""Tomato AI Control Plane & Admin UI (teams, keys, budgets, policies, prompts, evals, observability)."""

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from control_plane.eval_runner import launch_eval_background
from gateway.cache import semantic_cache
from gateway.router import circuit_breakers, normalize_policy
from shared.config import MODEL_CATALOG, PROVIDERS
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
