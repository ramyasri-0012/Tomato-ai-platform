"""Comprehensive test suite for Tomato AI Platform (M1-M8, G1-G3, Chaos, Bonus)."""

import json
import os
import sys
import tempfile
import unittest

try:
    import httpx
except ImportError:
    import httpx2 as httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.orders_db import MockOrdersDB
from agent.refund_agent import RefundResolutionAgent
from control_plane.app import app as cp_app
from gateway.app import app as gw_app
from gateway.budgets import rate_limiter
from gateway.cache import semantic_cache
from gateway.guardrails import redact_pii
from gateway.router import CircuitBreakerRegistry, circuit_breakers
from gateway.trace_worker import process_queue_event
from mcp_server.server import handle_jsonrpc
from shared.db import db
from shared.queue import trace_queue


class TestTomatoPlatform(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        db.db_path = self._tmp.name
        db.init_schema()
        rate_limiter.reset()
        semantic_cache.clear()
        circuit_breakers.reset()
        await trace_queue.start_worker(process_queue_event)

        self.gw_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gateway")
        self.cp_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=cp_app), base_url="http://control")

    async def asyncTearDown(self):
        await trace_queue.drain()
        await trace_queue.stop_worker()
        await self.gw_client.aclose()
        await self.cp_client.aclose()
        try:
            if getattr(db._local, "conn", None):
                db._local.conn.close()
                db._local.conn = None
            os.unlink(self._tmp.name)
        except OSError:
            pass

    async def test_eval_hooks_and_m1_streaming_tools(self):
        # GET /api/eval/providers
        pr = await self.gw_client.get("/api/eval/providers")
        self.assertEqual(pr.status_code, 200)
        providers = pr.json()["providers"]
        self.assertIn("openai", providers)
        self.assertGreaterEqual(len(providers), 2)

        # POST /api/eval/team
        tr = await self.gw_client.post("/api/eval/team", json={"rpm": 50, "budget_inr": 10.0, "blocked_topics": ["gambling"]})
        self.assertEqual(tr.status_code, 200)
        api_key = tr.json()["api_key"]
        self.assertTrue(api_key.startswith("tmt-"))

        # Unauthenticated -> 401
        unauth = await self.gw_client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(unauth.status_code, 401)

        # M1 Non-streaming with model="auto"
        r = await self.gw_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "Hello Tomato"}]},
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("choices", data)
        self.assertGreater(data["usage"]["total_tokens"], 0)

        # M1 Streaming SSE
        async with self.gw_client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "X-Tomato-No-Cache": "true"},
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Stream hello world"}]},
        ) as sr:
            self.assertEqual(sr.status_code, 200)
            lines = [line async for line in sr.aiter_lines() if line.startswith("data: ")]
            self.assertTrue(any("[DONE]" in l for l in lines))
            self.assertGreaterEqual(len(lines), 2)

        # M1 Tool calls
        tr_resp = await self.gw_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Check order ORD-1001"}],
                "tools": [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}],
            },
        )
        self.assertEqual(tr_resp.status_code, 200)
        self.assertIn("tool_calls", tr_resp.json()["choices"][0]["message"])

    async def test_m2_chaos_fallback_and_circuit_breaker(self):
        t = await self.gw_client.post("/api/eval/team", json={"rpm": 50})
        api_key = t.json()["api_key"]

        # Chaos fail-provider=gemini -> must still succeed via fallback!
        r = await self.gw_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Chaos": "fail-provider=gemini"},
            json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "Need fallback"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertNotEqual(r.headers.get("X-Tomato-Provider"), "gemini")
        self.assertEqual(r.headers.get("X-Tomato-Fallback"), "true")

        # Unit test circuit breaker state transitions
        cb = CircuitBreakerRegistry(failure_threshold=2, recovery_timeout=0.05)
        self.assertTrue(cb.allow_request("openai"))
        cb.record_failure("openai")
        cb.record_failure("openai")
        self.assertFalse(cb.allow_request("openai"))  # OPEN
        import time
        time.sleep(0.06)
        self.assertTrue(cb.allow_request("openai"))  # HALF_OPEN
        cb.record_success("openai")
        self.assertEqual(cb.snapshot()["openai"]["state"], "CLOSED")

    async def test_m3_rate_limit_and_budget(self):
        # RPM = 2
        t1 = await self.gw_client.post("/api/eval/team", json={"rpm": 2, "budget_inr": 10.0})
        k1 = t1.json()["api_key"]
        for _ in range(2):
            ok = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {k1}"}, json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(ok.status_code, 200)
        limited = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {k1}"}, json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(limited.status_code, 429)

        # Tiny INR budget -> exhausted after 1st call
        t2 = await self.gw_client.post("/api/eval/team", json={"rpm": 50, "budget_inr": 0.00001})
        k2 = t2.json()["api_key"]
        first = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {k2}"}, json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(first.status_code, 200)
        second = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {k2}"}, json={"model": "auto", "messages": [{"role": "user", "content": "another"}]})
        self.assertEqual(second.status_code, 429)
        self.assertEqual(second.json()["error"]["type"], "budget_exceeded")

    async def test_m4_semantic_cache_isolation(self):
        t1 = (await self.gw_client.post("/api/eval/team", json={"rpm": 50})).json()["api_key"]
        t2 = (await self.gw_client.post("/api/eval/team", json={"rpm": 50})).json()["api_key"]

        r1 = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {t1}"}, json={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato refund policy?"}]})
        self.assertEqual(r1.headers.get("X-Tomato-Cache"), "MISS")

        # Same team, same/similar query -> HIT
        r2 = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {t1}"}, json={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato refund policy?"}]})
        self.assertEqual(r2.headers.get("X-Tomato-Cache"), "HIT")

        # Different team -> MISS (isolated!)
        r3 = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {t2}"}, json={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato refund policy?"}]})
        self.assertEqual(r3.headers.get("X-Tomato-Cache"), "MISS")

    async def test_m5_guardrails_pii_hindi_topics_schema_repair(self):
        # PII redaction (English + Hindi)
        txt = "Call +91 9876543210 or email aarav@example.com, Aadhaar 1234 5678 9012, PAN ABCDE1234F, हिंदी फ़ोन: ९८७६५४३२१०"
        redacted, cnt = redact_pii(txt)
        self.assertNotIn("9876543210", redacted)
        self.assertNotIn("aarav@example.com", redacted)
        self.assertNotIn("1234 5678 9012", redacted)
        self.assertNotIn("ABCDE1234F", redacted)
        self.assertNotIn("९८७६५४३२१०", redacted)
        self.assertGreaterEqual(cnt, 5)

        t = (await self.gw_client.post("/api/eval/team", json={"rpm": 50, "blocked_topics": ["crypto"]})).json()["api_key"]

        # Blocked topic -> 400
        blk = await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {t}"}, json={"model": "auto", "messages": [{"role": "user", "content": "Tell me about crypto trading"}]})
        self.assertEqual(blk.status_code, 400)

        # JSON-schema validation + 1 automatic repair retry
        schema_resp = await self.gw_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {t}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "force_invalid_json please"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "refund_decision",
                        "schema": {
                            "type": "object",
                            "properties": {"status": {"type": "string"}, "amount": {"type": "integer"}},
                            "required": ["status", "amount"],
                        },
                    },
                },
            },
        )
        self.assertEqual(schema_resp.status_code, 200)
        parsed = json.loads(schema_resp.json()["choices"][0]["message"]["content"])
        self.assertIn("status", parsed)
        self.assertIn("amount", parsed)

    async def test_m6_prompts_evals_and_m7_observability(self):
        # Create prompt v1 & v2
        p1 = (await self.cp_client.post("/api/prompts", json={"name": "refund-helper", "template": "Help with {{order_id}}", "variables": ["order_id"]})).json()
        p2 = (await self.cp_client.post("/api/prompts", json={"name": "refund-helper", "template": "Resolve refund for {{order_id}} politely", "variables": ["order_id"]})).json()
        self.assertEqual(p2["version"], 2)

        # Promote v2 without deploy
        prom = await self.cp_client.post(f"/api/prompts/{p1['prompt_id']}/promote", json={"version": 2})
        self.assertEqual(prom.status_code, 200)

        # Create dataset & run eval
        ds = (await self.cp_client.post("/api/evals/datasets", json={
            "name": "refund-ds",
            "cases": [{"input": "Order ORD-1001", "variables": {"order_id": "ORD-1001"}, "expected_keywords": ["ORD-1001"]}],
        })).json()
        run = (await self.cp_client.post("/api/evals/runs", json={
            "dataset_id": ds["id"],
            "prompt_id": p1["prompt_id"],
            "versions": [1, 2],
            "models": ["gpt-4o-mini", "gemini-2.5-flash"],
        })).json()

        # Wait briefly for background eval job
        import asyncio
        await asyncio.sleep(0.15)
        done_run = (await self.cp_client.get(f"/api/evals/runs/{run['id']}")).json()
        self.assertEqual(done_run["status"], "completed")
        self.assertEqual(len(done_run["results"]["comparisons"]), 4)

    async def test_m8_refund_agent_shadow_ab_and_mcp(self):
        # Create team with A/B + Shadow config
        team = (await self.cp_client.post("/api/teams", json={
            "name": "refund-ops",
            "routing_policy": "cheapest",
            "rpm": 100,
            "ab_config": {"variants": [{"name": "A", "model": "gpt-4o-mini", "weight": 0.5}, {"name": "B", "model": "gemini-2.5-flash", "weight": 0.5}]},
            "shadow_config": {"sample_rate": 1.0, "candidate_model": "claude-3-5-haiku"},
        })).json()
        api_key = team["api_key"]

        # M8 Reference Agent
        orders = MockOrdersDB()
        agent = RefundResolutionAgent("http://gateway", api_key, db_store=orders, http_client=self.gw_client)
        res = await agent.resolve("Please refund my order ORD-1001, food was cold.")
        self.assertTrue(orders.orders["ORD-1001"]["refunded"])
        self.assertGreaterEqual(len(res["tool_calls"]), 2)

        # Trigger a non-tool request so shadow traffic runs
        await self.gw_client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "Summarize refund SLA"}]})
        await trace_queue.drain()

        # M7 Observability summary
        obs = (await self.cp_client.get("/api/observability/summary")).json()
        self.assertGreaterEqual(obs["total_requests"], 2)
        self.assertGreater(len(obs["spend_by_team"]), 0)

        # G3 Shadow report
        sh = (await self.cp_client.get("/api/observability/shadow")).json()
        self.assertGreaterEqual(sh["total_shadow_requests"], 1)

        # Bonus MCP server
        mcp_list = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertGreaterEqual(len(mcp_list["result"]["tools"]), 4)
        mcp_call = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_top_spending_teams", "arguments": {"hours": 24}}})
        self.assertIn("top_teams", mcp_call["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
