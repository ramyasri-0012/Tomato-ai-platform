"""Bonus: MCP (Model Context Protocol) JSON-RPC 2.0 server over stdio for Tomato AI Platform."""

import json
import sys
import time
from typing import Any

from shared.db import db

MCP_TOOLS = [
    {
        "name": "get_top_spending_teams",
        "description": "Find which teams spent the most (in INR) over the last N hours (default 24h).",
        "inputSchema": {
            "type": "object",
            "properties": {"hours": {"type": "number", "default": 24}},
        },
    },
    {
        "name": "get_observability_summary",
        "description": "Get gateway p50/p95 latency, error rate, cache hit rate, and spend by team.",
        "inputSchema": {
            "type": "object",
            "properties": {"hours": {"type": "number", "default": 24}},
        },
    },
    {
        "name": "list_recent_traces",
        "description": "List recent gateway request traces, optionally filtered by team_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "team_id": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "list_prompts",
        "description": "List all registered prompts and their active versions.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "get_top_spending_teams":
        hours = float(arguments.get("hours", 24))
        since_ts = time.time() - hours * 3600
        summary = db.get_observability_summary(since_ts=since_ts)
        return {"hours": hours, "top_teams": summary["spend_by_team"]}
    if name == "get_observability_summary":
        hours = float(arguments.get("hours", 24))
        since_ts = time.time() - hours * 3600
        return db.get_observability_summary(since_ts=since_ts)
    if name == "list_recent_traces":
        return {"traces": db.list_traces(team_id=arguments.get("team_id"), limit=int(arguments.get("limit", 20)))}
    if name == "list_prompts":
        return {"prompts": db.list_prompts()}
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc(req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "tomato-ai-platform-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name")
        args = params.get("arguments") or {}
        try:
            out = call_mcp_tool(tool_name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = handle_jsonrpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
