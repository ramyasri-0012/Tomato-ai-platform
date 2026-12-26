"""Background worker consuming trace and shadow-traffic events from the async queue."""

import time
from typing import Any

from gateway.cache import _cosine_similarity, _embed_text
from gateway.guardrails import redact_pii
from gateway.providers import provider_adapter
from shared.config import MODEL_BY_NAME
from shared.db import db


async def process_queue_event(event: dict[str, Any]) -> None:
    etype = event.get("type")
    if etype == "trace":
        payload = event["payload"]
        # Ensure previews are PII-redacted before persisting to trace store
        if payload.get("request_preview"):
            payload["request_preview"], _ = redact_pii(payload["request_preview"])
        if payload.get("response_preview"):
            payload["response_preview"], _ = redact_pii(payload["response_preview"])
        db.insert_trace(payload)

    elif etype == "shadow":
        payload = event["payload"]
        candidate_model = payload["candidate_model"]
        spec = MODEL_BY_NAME.get(candidate_model)
        if not spec:
            return
        t0 = time.perf_counter()
        cand_err = None
        cand_cost = 0.0
        sim = 0.0
        try:
            resp = await provider_adapter.complete(
                spec,
                payload["messages"],
                temperature=payload.get("temperature", 0.7),
                max_tokens=payload.get("max_tokens", 256),
            )
            cand_text = (resp["choices"][0]["message"].get("content") or "")
            cand_cost = resp.get("_tomato", {}).get("cost_inr", 0.0)
            prim_text = payload.get("primary_text") or ""
            v1 = _embed_text(prim_text)
            v2 = _embed_text(cand_text)
            sim = _cosine_similarity(v1, v2)
        except Exception as exc:
            cand_err = str(exc)
        cand_lat = (time.perf_counter() - t0) * 1000.0
        db.insert_shadow_log(
            {
                "request_id": payload["request_id"],
                "team_id": payload.get("team_id"),
                "primary_model": payload["primary_model"],
                "candidate_model": candidate_model,
                "primary_latency_ms": payload["primary_latency_ms"],
                "candidate_latency_ms": round(cand_lat, 2),
                "primary_cost_inr": payload["primary_cost_inr"],
                "candidate_cost_inr": cand_cost,
                "similarity_score": round(sim, 4),
                "candidate_error": cand_err,
            }
        )
