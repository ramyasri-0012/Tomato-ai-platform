"""Multi-provider LLM adapters (OpenAI, Anthropic, Gemini) with real HTTP & local simulator modes."""

import asyncio
import json
import re
import time
import uuid
from typing import Any, AsyncIterator, Optional

try:
    import httpx
except ImportError:
    import httpx2 as httpx

from shared.config import MODEL_BY_NAME, ModelSpec, settings


class ProviderError(Exception):
    """Raised when an upstream LLM provider fails with 429, 5xx, timeout, or chaos."""

    def __init__(self, provider: str, status_code: int, message: str):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.message = message


def compute_cost_inr(model_spec: ModelSpec, prompt_tokens: int, completion_tokens: int) -> float:
    cost = (prompt_tokens / 1000.0) * model_spec.input_inr_per_1k + (completion_tokens / 1000.0) * model_spec.output_inr_per_1k
    return round(cost, 6)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_order_id(text: str) -> str:
    m = re.search(r"(ORD[-_]?\d+|#?\d{4,6})", text, re.IGNORECASE)
    return m.group(1) if m else "ORD-1001"


def _simulate_response_content(messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]], response_format: Optional[dict[str, Any]], model_spec: ModelSpec) -> tuple[Optional[str], Optional[list[dict[str, Any]]]]:
    """Deterministic, intelligent local provider simulator for offline/CI/dev use."""
    last_msg = messages[-1] if messages else {}
    last_role = last_msg.get("role", "user")
    last_text = str(last_msg.get("content") or "")
    all_text = " ".join(str(m.get("content") or "") for m in messages)

    # 1. If a repair prompt is detected (from JSON-schema repair retry)
    if "repair the following json" in last_text.lower() or "fix the json" in last_text.lower():
        schema_match = re.search(r"REQUIRED_PROPERTIES:([^\n]+)", last_text)
        if schema_match:
            props = [p.strip() for p in schema_match.group(1).split(",") if p.strip()]
            repaired = {p: ("repaired_value" if p != "amount" else 100) for p in props}
            return json.dumps(repaired), None
        return json.dumps({"status": "ok", "repaired": True}), None

    # 2. If tools are provided and we haven't called a tool yet in the latest turn
    if tools and last_role == "user":
        tool_names = [t.get("function", {}).get("name", "") for t in tools if t.get("type") == "function"]
        order_id = _extract_order_id(all_text)
        if "lookup_order" in tool_names:
            return None, [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": json.dumps({"order_id": order_id}),
                    },
                }
            ]
        elif tool_names:
            return None, [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": tool_names[0], "arguments": json.dumps({"query": last_text[:80]})},
                }
            ]

    # 3. If the last message is a tool result, either chain next tool or give final answer
    if last_role == "tool":
        tool_outputs = [str(m.get("content") or "") for m in messages if m.get("role") == "tool"]
        called_tools = []
        for m in messages:
            for tc in (m.get("tool_calls") or []):
                called_tools.append(tc.get("function", {}).get("name"))
        tool_names = [t.get("function", {}).get("name", "") for t in (tools or []) if t.get("type") == "function"]
        order_id = _extract_order_id(all_text)

        if "lookup_order" in called_tools and "issue_refund" not in called_tools and "issue_refund" in tool_names:
            # Check if eligible
            if '"eligible": true' in tool_outputs[-1].lower() or "eligible" in tool_outputs[-1].lower():
                return None, [
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": "issue_refund",
                            "arguments": json.dumps({"order_id": order_id, "reason": "Customer requested refund within policy"}),
                        },
                    }
                ]
        return f"Refund resolution complete for {order_id} via {model_spec.model}. Details: {tool_outputs[-1][:160]}", None

    # 4. If JSON schema response_format is requested
    if response_format and response_format.get("type") in ("json_schema", "json_object"):
        schema = (response_format.get("json_schema") or {}).get("schema") or {}
        props = schema.get("properties") or {}
        if "force_invalid_json" in last_text.lower():
            return "NOT_VALID_JSON{{{", None
        obj = {}
        for k, v in props.items():
            t = v.get("type", "string")
            if t in ("integer", "number"):
                obj[k] = 42
            elif t == "boolean":
                obj[k] = True
            elif t == "array":
                obj[k] = []
            else:
                obj[k] = f"sample_{k}"
        if not obj:
            obj = {"answer": f"JSON response from {model_spec.model}", "status": "ok"}
        return json.dumps(obj), None

    # 5. Default conversational response
    return f"[{model_spec.provider}/{model_spec.model}] Processed: {last_text[:120]}", None


class ProviderAdapter:
    """Executes chat completion requests against real or simulated providers."""

    def __init__(self):
        self._client = httpx.AsyncClient(timeout=30.0)

    def _use_real_api(self, provider: str) -> bool:
        if settings.PROVIDER_MODE == "mock":
            return False
        key_map = {
            "openai": settings.OPENAI_API_KEY,
            "anthropic": settings.ANTHROPIC_API_KEY,
            "gemini": settings.GEMINI_API_KEY,
        }
        has_key = bool(key_map.get(provider))
        if settings.PROVIDER_MODE == "real":
            if not has_key:
                raise ProviderError(provider, 500, f"Missing API key for {provider} in real mode")
            return True
        return has_key  # auto mode

    async def complete(
        self,
        model_spec: ModelSpec,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 512,
        tools: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if self._use_real_api(model_spec.provider):
            return await self._call_real_non_stream(model_spec, messages, temperature, max_tokens, tools, response_format)

        # Simulated provider execution (fast, deterministic, realistic token counts)
        await asyncio.sleep(0.005)
        content, tool_calls = _simulate_response_content(messages, tools, response_format, model_spec)
        prompt_tokens = sum(_estimate_tokens(json.dumps(m)) for m in messages)
        completion_tokens = _estimate_tokens(content or json.dumps(tool_calls or []))
        total_tokens = prompt_tokens + completion_tokens
        cost_inr = compute_cost_inr(model_spec, prompt_tokens, completion_tokens)

        message_payload: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            message_payload["tool_calls"] = tool_calls

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_spec.model,
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            "_tomato": {
                "provider": model_spec.provider,
                "cost_inr": cost_inr,
            },
        }

    async def stream(
        self,
        model_spec: ModelSpec,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 512,
        tools: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields OpenAI-compatible SSE chunk dicts, ending with a usage/meta chunk."""
        resp = await self.complete(model_spec, messages, temperature, max_tokens, tools, response_format)
        choice = resp["choices"][0]
        msg = choice["message"]
        comp_id = resp["id"]
        created = resp["created"]

        if msg.get("tool_calls"):
            yield {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_spec.model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": msg["tool_calls"]}, "finish_reason": None}],
            }
        else:
            text = msg.get("content") or ""
            # Stream in small word chunks
            words = text.split(" ")
            for i, w in enumerate(words):
                piece = w if i == 0 else " " + w
                yield {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_spec.model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                await asyncio.sleep(0.001)

        yield {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_spec.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
            "usage": resp["usage"],
            "_tomato": resp["_tomato"],
        }

    async def _call_real_non_stream(
        self,
        model_spec: ModelSpec,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: Optional[list[dict[str, Any]]],
        response_format: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        if model_spec.provider == "openai":
            payload: dict[str, Any] = {
                "model": model_spec.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                payload["tools"] = tools
            if response_format:
                payload["response_format"] = response_format
            r = await self._client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                json=payload,
            )
            if r.status_code >= 400:
                raise ProviderError("openai", r.status_code, r.text)
            data = r.json()
            usage = data.get("usage") or {}
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            data["_tomato"] = {"provider": "openai", "cost_inr": compute_cost_inr(model_spec, pt, ct)}
            return data

        if model_spec.provider == "anthropic":
            sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
            chat_msgs = [m for m in messages if m.get("role") != "system"]
            payload = {
                "model": model_spec.model,
                "max_tokens": max_tokens,
                "messages": chat_msgs,
            }
            if sys_msgs:
                payload["system"] = "\n".join(str(s) for s in sys_msgs)
            r = await self._client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": settings.ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            if r.status_code >= 400:
                raise ProviderError("anthropic", r.status_code, r.text)
            data = r.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            usage = data.get("usage") or {}
            pt = usage.get("input_tokens", 0)
            ct = usage.get("output_tokens", 0)
            return {
                "id": data.get("id", f"chatcmpl-{uuid.uuid4().hex[:10]}"),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_spec.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "_tomato": {"provider": "anthropic", "cost_inr": compute_cost_inr(model_spec, pt, ct)},
            }

        if model_spec.provider == "gemini":
            contents = [{"role": "user" if m["role"] != "assistant" else "model", "parts": [{"text": str(m.get("content") or "")}]} for m in messages]
            r = await self._client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_spec.model}:generateContent?key={settings.GEMINI_API_KEY}",
                json={"contents": contents, "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}},
            )
            if r.status_code >= 400:
                raise ProviderError("gemini", r.status_code, r.text)
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            um = data.get("usageMetadata") or {}
            pt = um.get("promptTokenCount", 0)
            ct = um.get("candidatesTokenCount", 0)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_spec.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "_tomato": {"provider": "gemini", "cost_inr": compute_cost_inr(model_spec, pt, ct)},
            }

        raise ProviderError(model_spec.provider, 500, f"Unsupported provider {model_spec.provider}")


provider_adapter = ProviderAdapter()
