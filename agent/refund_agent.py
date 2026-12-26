"""Tomato Refund-Resolution Agent — communicates with LLMs ONLY via the Tomato AI Gateway."""

import json
from typing import Any, Optional

try:
    import httpx
except ImportError:
    import httpx2 as httpx

from agent.orders_db import MockOrdersDB, orders_db

REFUND_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up a Tomato food order by order_id and check refund eligibility.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue an INR refund for an eligible Tomato order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]


class RefundResolutionAgent:
    """Tool-calling agent that routes all LLM turns through /v1/chat/completions."""

    def __init__(self, gateway_url: str, api_key: str, db_store: MockOrdersDB = orders_db, http_client: Optional[httpx.AsyncClient] = None):
        self.gateway_url = gateway_url.rstrip("/")
        self.api_key = api_key
        self.db_store = db_store
        self._external_client = http_client

    def _execute_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "lookup_order":
            return json.dumps(self.db_store.lookup_order(args.get("order_id", "")))
        if name == "issue_refund":
            return json.dumps(self.db_store.issue_refund(args.get("order_id", ""), args.get("reason", "Customer request")))
        return json.dumps({"error": f"Unknown tool: {name}"})

    async def resolve(self, user_request: str, model: str = "auto", max_turns: int = 5) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are Tomato's Refund Resolution Agent. Always look up the order before issuing a refund.",
            },
            {"role": "user", "content": user_request},
        ]
        tool_history: list[dict[str, Any]] = []

        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(base_url=self.gateway_url, timeout=30.0)
        try:
            for _ in range(max_turns):
                url = "/v1/chat/completions" if self._external_client else f"{self.gateway_url}/v1/chat/completions"
                r = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": model, "messages": messages, "tools": REFUND_TOOLS, "temperature": 0.0},
                )
                r.raise_for_status()
                data = r.json()
                assistant_msg = data["choices"][0]["message"]
                messages.append(assistant_msg)

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    return {
                        "final_answer": assistant_msg.get("content") or "",
                        "tool_calls": tool_history,
                        "turns": len(tool_history) + 1,
                    }

                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    result_str = self._execute_tool(fn_name, fn_args)
                    tool_history.append({"tool": fn_name, "args": fn_args, "result": json.loads(result_str)})
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_str})

            return {"final_answer": "Max turns reached", "tool_calls": tool_history, "turns": max_turns}
        finally:
            if own_client:
                await client.aclose()
