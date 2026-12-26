"""Tomato AI Gateway (Data Plane) — OpenAI-compatible API with routing, fallbacks, cache, guardrails & async traces."""

import json
import random
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.budgets import RateLimitExceeded, check_team_budget, rate_limiter
from gateway.cache import semantic_cache
from gateway.guardrails import (
    PolicyViolationError,
    check_blocked_topics,
    check_response_against_schema,
    redact_messages,
    redact_pii,
)
from gateway.providers import ProviderError, provider_adapter
from gateway.router import (
    circuit_breakers,
    execute_with_resilience,
    normalize_policy,
    parse_chaos_providers,
    select_candidates,
)
from gateway.schemas import ChatCompletionRequest, EvalTeamRequest
from gateway.trace_worker import process_queue_event
from shared.config import MODEL_BY_NAME, PROVIDERS, settings
from shared.db import db
from shared.queue import trace_queue


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await trace_queue.start_worker(process_queue_event)
    yield
    await trace_queue.stop_worker()


app = FastAPI(title="Tomato AI Gateway", version="1.0.0", lifespan=lifespan)


def _extract_bearer(authorization: Optional[str]) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail={"error": {"message": "Missing or invalid Authorization: Bearer token", "type": "authentication_error"}})
    return authorization.split(" ", 1)[1].strip()


def _apply_prompt_registry(messages: list[dict[str, Any]], req: ChatCompletionRequest, header_prompt_id: Optional[str]) -> list[dict[str, Any]]:
    pid = req.prompt_id or header_prompt_id
    if not pid:
        return messages
    prompt_data = db.get_prompt(pid, req.prompt_version)
    if not prompt_data:
        return messages
    vars_dict = req.prompt_variables or {}
    rendered_template = prompt_data["template"]
    for k, v in vars_dict.items():
        rendered_template = rendered_template.replace(f"{{{{{k}}}}}", str(v))
    new_msgs = []
    if prompt_data["system_prompt"]:
        new_msgs.append({"role": "system", "content": prompt_data["system_prompt"]})
    new_msgs.extend(messages)
    if rendered_template:
        new_msgs.append({"role": "user", "content": rendered_template})
    return new_msgs


def _publish_trace(
    *,
    request_id: str,
    auth_ctx: Optional[dict[str, Any]],
    policy: str,
    provider: Optional[str],
    model: Optional[str],
    ab_variant: Optional[str],
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost_inr: float,
    latency_ms: float,
    gateway_overhead_ms: float,
    cache_hit: bool,
    fallback_used: bool,
    pii_redacted_count: int,
    status_code: int,
    error_message: Optional[str] = None,
    request_preview: Optional[str] = None,
    response_preview: Optional[str] = None,
) -> None:
    trace_queue.publish_nowait(
        {
            "type": "trace",
            "payload": {
                "request_id": request_id,
                "team_id": auth_ctx["team_id"] if auth_ctx else None,
                "api_key_id": auth_ctx["key_id"] if auth_ctx else None,
                "route": "/v1/chat/completions",
                "policy": policy,
                "provider": provider,
                "model": model,
                "ab_variant": ab_variant,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cost_inr": cost_inr,
                "latency_ms": round(latency_ms, 2),
                "gateway_overhead_ms": round(gateway_overhead_ms, 2),
                "cache_hit": cache_hit,
                "fallback_used": fallback_used,
                "pii_redacted_count": pii_redacted_count,
                "status_code": status_code,
                "error_message": error_message,
                "request_preview": (request_preview or "")[:300],
                "response_preview": (response_preview or "")[:300],
                "created_at": time.time(),
            },
        }
    )


def _maybe_schedule_shadow(
    *,
    request_id: str,
    auth_ctx: dict[str, Any],
    primary_model: str,
    primary_latency_ms: float,
    primary_cost_inr: float,
    primary_text: str,
    messages: list[dict[str, Any]],
    req: ChatCompletionRequest,
) -> None:
    shadow_cfg = auth_ctx.get("shadow_config") or {}
    rate = float(shadow_cfg.get("sample_rate", settings.SHADOW_SAMPLE_RATE))
    cand_model = shadow_cfg.get("candidate_model", settings.SHADOW_CANDIDATE_MODEL)
    if rate <= 0.0 or not cand_model or cand_model == primary_model:
        return
    if random.random() <= rate:
        trace_queue.publish_nowait(
            {
                "type": "shadow",
                "payload": {
                    "request_id": request_id,
                    "team_id": auth_ctx["team_id"],
                    "primary_model": primary_model,
                    "candidate_model": cand_model,
                    "primary_latency_ms": round(primary_latency_ms, 2),
                    "primary_cost_inr": primary_cost_inr,
                    "primary_text": primary_text,
                    "messages": messages,
                    "temperature": req.temperature or 0.7,
                    "max_tokens": req.max_tokens or 256,
                },
            }
        )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "providers": PROVIDERS,
        "circuit_breakers": circuit_breakers.snapshot(),
        "cache": semantic_cache.stats(),
        "queue_depth": trace_queue.qsize(),
    }


@app.get("/api/eval/providers")
async def eval_providers():
    if not settings.ENABLE_EVAL_HOOKS:
        raise HTTPException(status_code=404, detail="Eval hooks disabled")
    return {"providers": PROVIDERS}


@app.post("/api/eval/team")
async def eval_create_team(body: Optional[EvalTeamRequest] = None):
    if not settings.ENABLE_EVAL_HOOKS:
        raise HTTPException(status_code=404, detail="Eval hooks disabled")
    req = body or EvalTeamRequest()
    created = db.create_team_with_key(
        name=req.name or f"eval-team-{uuid.uuid4().hex[:6]}",
        routing_policy=normalize_policy(req.routing_policy),
        rpm=req.rpm if req.rpm is not None else 60,
        budget_inr=req.budget_inr,
        budget_tokens=req.budget_tokens,
        blocked_topics=req.blocked_topics or [],
    )
    return {"api_key": created["api_key"], "team_id": created["team_id"], "rpm": created["rpm"]}


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_tomato_chaos: Optional[str] = Header(default=None),
    x_tomato_prompt_id: Optional[str] = Header(default=None),
    x_tomato_no_cache: Optional[str] = Header(default=None),
):
    t_start = time.perf_counter()
    request_id = f"req_{uuid.uuid4().hex[:12]}"

    # 1. Auth
    token = _extract_bearer(authorization)
    auth_ctx = db.get_auth_context(token)
    if not auth_ctx:
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key", "type": "authentication_error"}})

    policy = normalize_policy(req.routing_policy or auth_ctx["routing_policy"])

    # 2. Rate Limit & Budget
    try:
        rate_limiter.check_and_consume(auth_ctx["key_id"], auth_ctx["rpm_limit"])
        check_team_budget(auth_ctx)
    except RateLimitExceeded as exc:
        _publish_trace(
            request_id=request_id,
            auth_ctx=auth_ctx,
            policy=policy,
            provider=None,
            model=req.model,
            ab_variant=None,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_inr=0.0,
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            gateway_overhead_ms=(time.perf_counter() - t_start) * 1000.0,
            cache_hit=False,
            fallback_used=False,
            pii_redacted_count=0,
            status_code=429,
            error_message=exc.message,
        )
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(exc.retry_after)},
            content={"error": {"message": exc.message, "type": exc.error_type}},
        )

    # 3. Prompt Registry & Guardrails
    raw_messages = [m.model_dump(exclude_none=True) for m in req.messages]
    raw_messages = _apply_prompt_registry(raw_messages, req, x_tomato_prompt_id)

    try:
        check_blocked_topics(raw_messages, auth_ctx.get("blocked_topics") or [])
    except PolicyViolationError as exc:
        _publish_trace(
            request_id=request_id,
            auth_ctx=auth_ctx,
            policy=policy,
            provider=None,
            model=req.model,
            ab_variant=None,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_inr=0.0,
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            gateway_overhead_ms=(time.perf_counter() - t_start) * 1000.0,
            cache_hit=False,
            fallback_used=False,
            pii_redacted_count=0,
            status_code=400,
            error_message=exc.message,
        )
        return JSONResponse(
            status_code=400,
            content={"error": {"message": exc.message, "type": "policy_violation", "topic": exc.topic}},
        )

    messages, pii_count = redact_messages(raw_messages)
    req_preview = " | ".join(str(m.get("content") or "") for m in messages[-2:])

    # 4. Routing & A/B Selection
    candidates, ab_variant = select_candidates(req.model, policy, auth_ctx.get("ab_config"))
    chaos_providers = parse_chaos_providers(x_tomato_chaos)

    # 5. Semantic Cache Lookup
    sys_prompt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
    cache_ns = semantic_cache.build_namespace(req.model, policy, sys_prompt, req.response_format)
    query_text = semantic_cache.build_query_text(messages)
    can_cache = (
        x_tomato_no_cache != "true"
        and not chaos_providers
        and semantic_cache.is_cacheable(req.tools, req.temperature, messages)
    )

    if can_cache:
        cached = semantic_cache.lookup(auth_ctx["team_id"], cache_ns, query_text)
        if cached is not None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            _publish_trace(
                request_id=request_id,
                auth_ctx=auth_ctx,
                policy=policy,
                provider=cached.get("_tomato", {}).get("provider", "cache"),
                model=cached.get("model", req.model),
                ab_variant=ab_variant,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost_inr=0.0,
                latency_ms=total_ms,
                gateway_overhead_ms=total_ms,
                cache_hit=True,
                fallback_used=False,
                pii_redacted_count=pii_count,
                status_code=200,
                request_preview=req_preview,
                response_preview=str(cached["choices"][0]["message"].get("content") or ""),
            )
            if req.stream:
                async def _cached_sse():
                    text = cached["choices"][0]["message"].get("content") or ""
                    chunk = {
                        "id": cached["id"],
                        "object": "chat.completion.chunk",
                        "created": cached["created"],
                        "model": cached["model"],
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                return StreamingResponse(_cached_sse(), media_type="text/event-stream", headers={"X-Tomato-Cache": "HIT"})
            clean_resp = {k: v for k, v in cached.items() if k != "_tomato"}
            return JSONResponse(content=clean_resp, headers={"X-Tomato-Cache": "HIT"})

    # 6. Streaming Path
    if req.stream:
        # Select first healthy non-chaos candidate for stream
        chosen_spec = None
        fallback_used = False
        for idx, spec in enumerate(candidates):
            if spec.provider in chaos_providers:
                fallback_used = True
                continue
            if not circuit_breakers.allow_request(spec.provider):
                fallback_used = True
                continue
            chosen_spec = spec
            if idx > 0:
                fallback_used = True
            break

        if not chosen_spec:
            raise HTTPException(status_code=503, detail={"error": {"message": "All providers unavailable", "type": "provider_error"}})

        pre_stream_overhead_ms = (time.perf_counter() - t_start) * 1000.0

        async def _sse_generator():
            usage_info = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            cost_inr = 0.0
            collected_text = []
            try:
                async for chunk in provider_adapter.stream(
                    chosen_spec,
                    messages,
                    temperature=req.temperature or 0.7,
                    max_tokens=req.max_tokens or 512,
                    tools=req.tools,
                    response_format=req.response_format,
                ):
                    if "_tomato" in chunk:
                        cost_inr = chunk["_tomato"].get("cost_inr", 0.0)
                    if "usage" in chunk and chunk["usage"]:
                        usage_info = chunk["usage"]
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content"):
                        collected_text.append(delta["content"])
                    out_chunk = {k: v for k, v in chunk.items() if k != "_tomato"}
                    yield f"data: {json.dumps(out_chunk)}\n\n"
                circuit_breakers.record_success(chosen_spec.provider)
                yield "data: [DONE]\n\n"
            finally:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                db.record_usage(auth_ctx["team_id"], usage_info["total_tokens"], cost_inr)
                _publish_trace(
                    request_id=request_id,
                    auth_ctx=auth_ctx,
                    policy=policy,
                    provider=chosen_spec.provider,
                    model=chosen_spec.model,
                    ab_variant=ab_variant,
                    prompt_tokens=usage_info["prompt_tokens"],
                    completion_tokens=usage_info["completion_tokens"],
                    total_tokens=usage_info["total_tokens"],
                    cost_inr=cost_inr,
                    latency_ms=total_ms,
                    gateway_overhead_ms=pre_stream_overhead_ms,
                    cache_hit=False,
                    fallback_used=fallback_used,
                    pii_redacted_count=pii_count,
                    status_code=200,
                    request_preview=req_preview,
                    response_preview="".join(collected_text),
                )

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "X-Tomato-Provider": chosen_spec.provider,
                "X-Tomato-Model": chosen_spec.model,
                "X-Tomato-Cache": "MISS",
                "X-Tomato-Fallback": "true" if fallback_used else "false",
                "X-Tomato-Overhead-Ms": f"{pre_stream_overhead_ms:.2f}",
            },
        )

    # 7. Non-Streaming Path with Resilience + JSON-Schema Repair Retry
    t_pre_provider = time.perf_counter()
    pre_overhead_ms = (t_pre_provider - t_start) * 1000.0

    async def _call(spec):
        return await provider_adapter.complete(
            spec,
            messages,
            temperature=req.temperature or 0.7,
            max_tokens=req.max_tokens or 512,
            tools=req.tools,
            response_format=req.response_format,
        )

    try:
        resp, used_spec, fallback_used = await execute_with_resilience(
            candidates, _call, chaos_providers=chaos_providers
        )
    except ProviderError as exc:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        _publish_trace(
            request_id=request_id,
            auth_ctx=auth_ctx,
            policy=policy,
            provider=exc.provider,
            model=req.model,
            ab_variant=ab_variant,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_inr=0.0,
            latency_ms=total_ms,
            gateway_overhead_ms=pre_overhead_ms,
            cache_hit=False,
            fallback_used=True,
            pii_redacted_count=pii_count,
            status_code=503,
            error_message=exc.message,
            request_preview=req_preview,
        )
        return JSONResponse(status_code=503, content={"error": {"message": exc.message, "type": "provider_error"}})

    # JSON-schema validation + 1 automatic repair retry
    msg_obj = resp["choices"][0]["message"]
    schema_err = check_response_against_schema(msg_obj.get("content"), req.response_format)
    if schema_err:
        schema = (req.response_format or {}).get("json_schema", {}).get("schema", {})
        req_props = ", ".join((schema.get("properties") or {}).keys())
        repair_msgs = messages + [
            {"role": "assistant", "content": str(msg_obj.get("content") or "")},
            {
                "role": "user",
                "content": f"Repair the following JSON to satisfy schema error ({schema_err}). REQUIRED_PROPERTIES:{req_props}",
            },
        ]
        try:
            repair_resp = await provider_adapter.complete(
                used_spec,
                repair_msgs,
                temperature=0.0,
                max_tokens=req.max_tokens or 512,
                response_format=req.response_format,
            )
            # Accumulate token usage from repair retry
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                resp["usage"][k] = resp["usage"].get(k, 0) + repair_resp["usage"].get(k, 0)
            resp["_tomato"]["cost_inr"] = round(
                resp["_tomato"]["cost_inr"] + repair_resp["_tomato"]["cost_inr"], 6
            )
            resp["choices"][0]["message"] = repair_resp["choices"][0]["message"]
        except Exception:
            pass

    usage = resp.get("usage") or {}
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    tt = usage.get("total_tokens", pt + ct)
    cost_inr = resp.get("_tomato", {}).get("cost_inr", 0.0)

    db.record_usage(auth_ctx["team_id"], tt, cost_inr)
    if can_cache:
        semantic_cache.store(auth_ctx["team_id"], cache_ns, query_text, resp)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    resp_text = str(resp["choices"][0]["message"].get("content") or "")
    _publish_trace(
        request_id=request_id,
        auth_ctx=auth_ctx,
        policy=policy,
        provider=used_spec.provider,
        model=used_spec.model,
        ab_variant=ab_variant,
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=tt,
        cost_inr=cost_inr,
        latency_ms=total_ms,
        gateway_overhead_ms=pre_overhead_ms,
        cache_hit=False,
        fallback_used=fallback_used,
        pii_redacted_count=pii_count,
        status_code=200,
        request_preview=req_preview,
        response_preview=resp_text,
    )

    _maybe_schedule_shadow(
        request_id=request_id,
        auth_ctx=auth_ctx,
        primary_model=used_spec.model,
        primary_latency_ms=total_ms,
        primary_cost_inr=cost_inr,
        primary_text=resp_text,
        messages=messages,
        req=req,
    )

    clean_resp = {k: v for k, v in resp.items() if k != "_tomato"}
    return JSONResponse(
        content=clean_resp,
        headers={
            "X-Tomato-Provider": used_spec.provider,
            "X-Tomato-Model": used_spec.model,
            "X-Tomato-Cache": "MISS",
            "X-Tomato-Fallback": "true" if fallback_used else "false",
            "X-Tomato-PII-Redacted": str(pii_count),
            "X-Tomato-Overhead-Ms": f"{pre_overhead_ms:.2f}",
        },
    )
