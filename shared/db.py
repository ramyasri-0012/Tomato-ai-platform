"""SQLite WAL storage layer for Tomato AI Platform control plane & trace store."""

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Optional

from shared.config import settings

_LOCK = threading.Lock()


def _get_conn(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or settings.DATABASE_PATH
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


class Database:
    """Thread-safe SQLite database wrapper for teams, keys, prompts, evals, and traces."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.DATABASE_PATH
        self._local = threading.local()
        self.init_schema()

    @contextmanager
    def conn(self):
        with _LOCK:
            c = getattr(self._local, "conn", None)
            if c is None or getattr(self._local, "db_path", None) != self.db_path:
                c = _get_conn(self.db_path)
                self._local.conn = c
                self._local.db_path = self.db_path
            try:
                yield c
                c.commit()
            except Exception:
                c.rollback()
                raise

    def init_schema(self) -> None:
        with self.conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS teams (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    routing_policy TEXT NOT NULL DEFAULT 'cheapest',
                    budget_inr REAL,
                    budget_tokens INTEGER,
                    spent_inr REAL NOT NULL DEFAULT 0.0,
                    spent_tokens INTEGER NOT NULL DEFAULT 0,
                    blocked_topics TEXT NOT NULL DEFAULT '[]',
                    ab_config TEXT,
                    shadow_config TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
                    key_value TEXT UNIQUE NOT NULL,
                    label TEXT NOT NULL DEFAULT 'default',
                    rpm_limit INTEGER NOT NULL DEFAULT 60,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prompts (
                    id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    active_version INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prompt_versions (
                    id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    template TEXT NOT NULL,
                    variables TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    UNIQUE(prompt_id, version)
                );

                CREATE TABLE IF NOT EXISTS eval_datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    cases TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
                    prompt_id TEXT NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
                    versions TEXT NOT NULL,
                    models TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    results TEXT,
                    created_at REAL NOT NULL,
                    completed_at REAL
                );

                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    team_id TEXT,
                    api_key_id TEXT,
                    route TEXT NOT NULL,
                    policy TEXT NOT NULL,
                    provider TEXT,
                    model TEXT,
                    ab_variant TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_inr REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    gateway_overhead_ms REAL NOT NULL DEFAULT 0.0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER NOT NULL DEFAULT 200,
                    error_message TEXT,
                    request_preview TEXT,
                    response_preview TEXT,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_traces_team_created ON traces(team_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);

                CREATE TABLE IF NOT EXISTS shadow_logs (
                    id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    team_id TEXT,
                    primary_model TEXT NOT NULL,
                    candidate_model TEXT NOT NULL,
                    primary_latency_ms REAL NOT NULL,
                    candidate_latency_ms REAL NOT NULL,
                    primary_cost_inr REAL NOT NULL,
                    candidate_cost_inr REAL NOT NULL,
                    similarity_score REAL NOT NULL,
                    candidate_error TEXT,
                    created_at REAL NOT NULL
                );
                """
            )

    # ---- Teams & API Keys ----

    def create_team_with_key(
        self,
        name: str,
        routing_policy: str = "cheapest",
        rpm: int = 60,
        budget_inr: Optional[float] = None,
        budget_tokens: Optional[int] = None,
        blocked_topics: Optional[list[str]] = None,
        ab_config: Optional[dict[str, Any]] = None,
        shadow_config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        team_id = f"team_{uuid.uuid4().hex[:10]}"
        key_id = f"key_{uuid.uuid4().hex[:10]}"
        api_key = f"tmt-{uuid.uuid4().hex}"
        now = time.time()
        with self.conn() as c:
            c.execute(
                """
                INSERT INTO teams (id, name, routing_policy, budget_inr, budget_tokens, blocked_topics, ab_config, shadow_config, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    team_id,
                    name,
                    routing_policy,
                    budget_inr,
                    budget_tokens,
                    json.dumps(blocked_topics or []),
                    json.dumps(ab_config) if ab_config else None,
                    json.dumps(shadow_config) if shadow_config else None,
                    now,
                ),
            )
            c.execute(
                """
                INSERT INTO api_keys (id, team_id, key_value, label, rpm_limit, is_active, created_at)
                VALUES (?, ?, ?, 'default', ?, 1, ?)
                """,
                (key_id, team_id, api_key, rpm, now),
            )
        return {
            "team_id": team_id,
            "name": name,
            "routing_policy": routing_policy,
            "budget_inr": budget_inr,
            "budget_tokens": budget_tokens,
            "blocked_topics": blocked_topics or [],
            "key_id": key_id,
            "api_key": api_key,
            "rpm": rpm,
        }

    def create_api_key(self, team_id: str, label: str = "extra", rpm: int = 60) -> dict[str, Any]:
        key_id = f"key_{uuid.uuid4().hex[:10]}"
        api_key = f"tmt-{uuid.uuid4().hex}"
        now = time.time()
        with self.conn() as c:
            c.execute(
                "INSERT INTO api_keys (id, team_id, key_value, label, rpm_limit, is_active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                (key_id, team_id, api_key, label, rpm, now),
            )
        return {"key_id": key_id, "team_id": team_id, "api_key": api_key, "label": label, "rpm": rpm}

    def get_auth_context(self, api_key: str) -> Optional[dict[str, Any]]:
        with self.conn() as c:
            row = c.execute(
                """
                SELECT k.id as key_id, k.rpm_limit, k.is_active,
                       t.id as team_id, t.name as team_name, t.routing_policy,
                       t.budget_inr, t.budget_tokens, t.spent_inr, t.spent_tokens,
                       t.blocked_topics, t.ab_config, t.shadow_config
                FROM api_keys k
                JOIN teams t ON t.id = k.team_id
                WHERE k.key_value = ? AND k.is_active = 1
                """,
                (api_key,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["blocked_topics"] = json.loads(d["blocked_topics"] or "[]")
        d["ab_config"] = json.loads(d["ab_config"]) if d["ab_config"] else None
        d["shadow_config"] = json.loads(d["shadow_config"]) if d["shadow_config"] else None
        return d

    def list_teams(self) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM teams ORDER BY created_at DESC").fetchall()
            keys = c.execute("SELECT id, team_id, label, rpm_limit, is_active, substr(key_value, 1, 10) || '...' as key_prefix, created_at FROM api_keys").fetchall()
        keys_by_team: dict[str, list[dict[str, Any]]] = {}
        for k in keys:
            kd = dict(k)
            keys_by_team.setdefault(kd["team_id"], []).append(kd)
        res = []
        for r in rows:
            d = dict(r)
            d["blocked_topics"] = json.loads(d["blocked_topics"] or "[]")
            d["ab_config"] = json.loads(d["ab_config"]) if d["ab_config"] else None
            d["shadow_config"] = json.loads(d["shadow_config"]) if d["shadow_config"] else None
            d["keys"] = keys_by_team.get(d["id"], [])
            res.append(d)
        return res

    def update_team(self, team_id: str, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        allowed = {"name", "routing_policy", "budget_inr", "budget_tokens", "blocked_topics", "ab_config", "shadow_config"}
        fields = []
        values = []
        for k, v in updates.items():
            if k not in allowed:
                continue
            if k in ("blocked_topics", "ab_config", "shadow_config"):
                v = json.dumps(v) if v is not None else None
            fields.append(f"{k} = ?")
            values.append(v)
        if not fields:
            return None
        values.append(team_id)
        with self.conn() as c:
            c.execute(f"UPDATE teams SET {', '.join(fields)} WHERE id = ?", values)
            row = c.execute("SELECT * FROM teams WHERE id = ?", (team_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["blocked_topics"] = json.loads(d["blocked_topics"] or "[]")
        d["ab_config"] = json.loads(d["ab_config"]) if d["ab_config"] else None
        d["shadow_config"] = json.loads(d["shadow_config"]) if d["shadow_config"] else None
        return d

    def record_usage(self, team_id: str, tokens: int, cost_inr: float) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE teams SET spent_tokens = spent_tokens + ?, spent_inr = spent_inr + ? WHERE id = ?",
                (tokens, cost_inr, team_id),
            )

    # ---- Prompts ----

    def create_or_add_prompt_version(
        self,
        name: str,
        template: str,
        system_prompt: str = "",
        variables: Optional[list[str]] = None,
        description: str = "",
        promote: bool = False,
    ) -> dict[str, Any]:
        now = time.time()
        with self.conn() as c:
            row = c.execute("SELECT * FROM prompts WHERE name = ?", (name,)).fetchone()
            if row:
                prompt_id = row["id"]
                max_v = c.execute(
                    "SELECT COALESCE(MAX(version), 0) as mv FROM prompt_versions WHERE prompt_id = ?",
                    (prompt_id,),
                ).fetchone()["mv"]
                version = max_v + 1
                if promote:
                    c.execute("UPDATE prompts SET active_version = ? WHERE id = ?", (version, prompt_id))
            else:
                prompt_id = f"prm_{uuid.uuid4().hex[:10]}"
                version = 1
                c.execute(
                    "INSERT INTO prompts (id, name, description, active_version, created_at) VALUES (?, ?, ?, ?, ?)",
                    (prompt_id, name, description, version, now),
                )
            pv_id = f"prv_{uuid.uuid4().hex[:10]}"
            c.execute(
                "INSERT INTO prompt_versions (id, prompt_id, version, system_prompt, template, variables, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (pv_id, prompt_id, version, system_prompt, template, json.dumps(variables or []), now),
            )
            active_v = c.execute("SELECT active_version FROM prompts WHERE id = ?", (prompt_id,)).fetchone()["active_version"]
        return {
            "prompt_id": prompt_id,
            "name": name,
            "version": version,
            "active_version": active_v,
            "system_prompt": system_prompt,
            "template": template,
            "variables": variables or [],
        }

    def promote_prompt_version(self, prompt_id: str, version: int) -> bool:
        with self.conn() as c:
            exists = c.execute(
                "SELECT 1 FROM prompt_versions WHERE prompt_id = ? AND version = ?",
                (prompt_id, version),
            ).fetchone()
            if not exists:
                return False
            c.execute("UPDATE prompts SET active_version = ? WHERE id = ?", (version, prompt_id))
        return True

    def get_prompt(self, prompt_id_or_name: str, version: Optional[int] = None) -> Optional[dict[str, Any]]:
        with self.conn() as c:
            p = c.execute(
                "SELECT * FROM prompts WHERE id = ? OR name = ?",
                (prompt_id_or_name, prompt_id_or_name),
            ).fetchone()
            if not p:
                return None
            target_v = version if version is not None else p["active_version"]
            pv = c.execute(
                "SELECT * FROM prompt_versions WHERE prompt_id = ? AND version = ?",
                (p["id"], target_v),
            ).fetchone()
            if not pv:
                return None
        return {
            "prompt_id": p["id"],
            "name": p["name"],
            "active_version": p["active_version"],
            "version": pv["version"],
            "system_prompt": pv["system_prompt"],
            "template": pv["template"],
            "variables": json.loads(pv["variables"] or "[]"),
        }

    def list_prompts(self) -> list[dict[str, Any]]:
        with self.conn() as c:
            prompts = c.execute("SELECT * FROM prompts ORDER BY created_at DESC").fetchall()
            versions = c.execute("SELECT * FROM prompt_versions ORDER BY version ASC").fetchall()
        v_map: dict[str, list[dict[str, Any]]] = {}
        for v in versions:
            vd = dict(v)
            vd["variables"] = json.loads(vd["variables"] or "[]")
            v_map.setdefault(vd["prompt_id"], []).append(vd)
        res = []
        for p in prompts:
            pd = dict(p)
            pd["versions"] = v_map.get(pd["id"], [])
            res.append(pd)
        return res

    # ---- Evals ----

    def create_eval_dataset(self, name: str, cases: list[dict[str, Any]], description: str = "") -> dict[str, Any]:
        ds_id = f"ds_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self.conn() as c:
            c.execute(
                "INSERT INTO eval_datasets (id, name, description, cases, created_at) VALUES (?, ?, ?, ?, ?)",
                (ds_id, name, description, json.dumps(cases), now),
            )
        return {"id": ds_id, "name": name, "description": description, "cases": cases, "created_at": now}

    def get_eval_dataset(self, dataset_id: str) -> Optional[dict[str, Any]]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM eval_datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["cases"] = json.loads(d["cases"] or "[]")
        return d

    def list_eval_datasets(self) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM eval_datasets ORDER BY created_at DESC").fetchall()
        res = []
        for r in rows:
            d = dict(r)
            d["cases"] = json.loads(d["cases"] or "[]")
            res.append(d)
        return res

    def create_eval_run(self, dataset_id: str, prompt_id: str, versions: list[int], models: list[str]) -> dict[str, Any]:
        run_id = f"eval_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self.conn() as c:
            c.execute(
                "INSERT INTO eval_runs (id, dataset_id, prompt_id, versions, models, status, created_at) VALUES (?, ?, ?, ?, ?, 'running', ?)",
                (run_id, dataset_id, prompt_id, json.dumps(versions), json.dumps(models), now),
            )
        return {"id": run_id, "dataset_id": dataset_id, "prompt_id": prompt_id, "versions": versions, "models": models, "status": "running", "created_at": now}

    def complete_eval_run(self, run_id: str, results: dict[str, Any], status: str = "completed") -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE eval_runs SET status = ?, results = ?, completed_at = ? WHERE id = ?",
                (status, json.dumps(results), time.time(), run_id),
            )

    def get_eval_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["versions"] = json.loads(d["versions"])
        d["models"] = json.loads(d["models"])
        d["results"] = json.loads(d["results"]) if d["results"] else None
        return d

    def list_eval_runs(self) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 50").fetchall()
        res = []
        for r in rows:
            d = dict(r)
            d["versions"] = json.loads(d["versions"])
            d["models"] = json.loads(d["models"])
            d["results"] = json.loads(d["results"]) if d["results"] else None
            res.append(d)
        return res

    # ---- Traces & Shadow Logs ----

    def insert_trace(self, trace: dict[str, Any]) -> None:
        with self.conn() as c:
            c.execute(
                """
                INSERT INTO traces (
                    id, request_id, team_id, api_key_id, route, policy, provider, model, ab_variant,
                    prompt_tokens, completion_tokens, total_tokens, cost_inr, latency_ms,
                    gateway_overhead_ms, cache_hit, fallback_used, pii_redacted_count,
                    status_code, error_message, request_preview, response_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.get("id") or f"tr_{uuid.uuid4().hex[:12]}",
                    trace["request_id"],
                    trace.get("team_id"),
                    trace.get("api_key_id"),
                    trace.get("route", "/v1/chat/completions"),
                    trace.get("policy", "cheapest"),
                    trace.get("provider"),
                    trace.get("model"),
                    trace.get("ab_variant"),
                    trace.get("prompt_tokens", 0),
                    trace.get("completion_tokens", 0),
                    trace.get("total_tokens", 0),
                    trace.get("cost_inr", 0.0),
                    trace.get("latency_ms", 0.0),
                    trace.get("gateway_overhead_ms", 0.0),
                    1 if trace.get("cache_hit") else 0,
                    1 if trace.get("fallback_used") else 0,
                    trace.get("pii_redacted_count", 0),
                    trace.get("status_code", 200),
                    trace.get("error_message"),
                    trace.get("request_preview"),
                    trace.get("response_preview"),
                    trace.get("created_at") or time.time(),
                ),
            )

    def list_traces(self, team_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.conn() as c:
            if team_id:
                rows = c.execute(
                    "SELECT * FROM traces WHERE team_id = ? ORDER BY created_at DESC LIMIT ?",
                    (team_id, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def insert_shadow_log(self, log: dict[str, Any]) -> None:
        with self.conn() as c:
            c.execute(
                """
                INSERT INTO shadow_logs (
                    id, request_id, team_id, primary_model, candidate_model,
                    primary_latency_ms, candidate_latency_ms, primary_cost_inr,
                    candidate_cost_inr, similarity_score, candidate_error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"shd_{uuid.uuid4().hex[:10]}",
                    log["request_id"],
                    log.get("team_id"),
                    log["primary_model"],
                    log["candidate_model"],
                    log["primary_latency_ms"],
                    log["candidate_latency_ms"],
                    log["primary_cost_inr"],
                    log["candidate_cost_inr"],
                    log["similarity_score"],
                    log.get("candidate_error"),
                    time.time(),
                ),
            )

    def get_shadow_report(self) -> dict[str, Any]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM shadow_logs ORDER BY created_at DESC LIMIT 200").fetchall()
        logs = [dict(r) for r in rows]
        if not logs:
            return {"total_shadow_requests": 0, "logs": []}
        avg_sim = sum(l["similarity_score"] for l in logs) / len(logs)
        avg_prim_lat = sum(l["primary_latency_ms"] for l in logs) / len(logs)
        avg_cand_lat = sum(l["candidate_latency_ms"] for l in logs) / len(logs)
        return {
            "total_shadow_requests": len(logs),
            "avg_similarity": round(avg_sim, 4),
            "avg_primary_latency_ms": round(avg_prim_lat, 2),
            "avg_candidate_latency_ms": round(avg_cand_lat, 2),
            "logs": logs[:30],
        }

    def get_observability_summary(self, since_ts: Optional[float] = None) -> dict[str, Any]:
        with self.conn() as c:
            if since_ts:
                rows = c.execute("SELECT * FROM traces WHERE created_at >= ?", (since_ts,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM traces").fetchall()
            team_rows = c.execute("SELECT id, name, spent_inr, spent_tokens, budget_inr FROM teams").fetchall()
        traces = [dict(r) for r in rows]
        total = len(traces)
        latencies = sorted([t["latency_ms"] for t in traces])
        p50 = latencies[int(0.50 * (total - 1))] if total else 0.0
        p95 = latencies[int(0.95 * (total - 1))] if total else 0.0
        errors = sum(1 for t in traces if t["status_code"] >= 400)
        cache_hits = sum(1 for t in traces if t["cache_hit"])
        fallbacks = sum(1 for t in traces if t["fallback_used"])
        total_spend = sum(t["cost_inr"] for t in traces)

        spend_by_team: dict[str, dict[str, Any]] = {}
        team_names = {r["id"]: r["name"] for r in team_rows}
        for t in traces:
            tid = t["team_id"] or "unknown"
            entry = spend_by_team.setdefault(
                tid,
                {
                    "team_id": tid,
                    "team_name": team_names.get(tid, tid),
                    "requests": 0,
                    "tokens": 0,
                    "spend_inr": 0.0,
                    "errors": 0,
                },
            )
            entry["requests"] += 1
            entry["tokens"] += t["total_tokens"]
            entry["spend_inr"] = round(entry["spend_inr"] + t["cost_inr"], 6)
            if t["status_code"] >= 400:
                entry["errors"] += 1

        ab_metrics: dict[str, dict[str, Any]] = {}
        for t in traces:
            v = t.get("ab_variant")
            if not v:
                continue
            ab = ab_metrics.setdefault(v, {"variant": v, "requests": 0, "errors": 0, "total_latency_ms": 0.0, "total_cost_inr": 0.0})
            ab["requests"] += 1
            if t["status_code"] >= 400:
                ab["errors"] += 1
            ab["total_latency_ms"] += t["latency_ms"]
            ab["total_cost_inr"] += t["cost_inr"]
        for ab in ab_metrics.values():
            ab["avg_latency_ms"] = round(ab["total_latency_ms"] / ab["requests"], 2) if ab["requests"] else 0.0

        return {
            "total_requests": total,
            "error_rate": round(errors / total, 4) if total else 0.0,
            "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
            "fallback_rate": round(fallbacks / total, 4) if total else 0.0,
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "total_spend_inr": round(total_spend, 6),
            "spend_by_team": sorted(spend_by_team.values(), key=lambda x: x["spend_inr"], reverse=True),
            "ab_metrics": list(ab_metrics.values()),
        }


# Default singleton instance (can be overridden in tests)
db = Database()
