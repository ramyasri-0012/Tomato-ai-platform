"""G2 Load Test: 50 concurrent SSE streams measuring gateway overhead p50 and p95 (< 50 ms target)."""

import asyncio
import os
import sys
import time

try:
    import httpx
except ImportError:
    import httpx2 as httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gateway.app import app
from shared.db import db
from shared.queue import trace_queue
from gateway.trace_worker import process_queue_event


async def run_load_test(concurrency: int = 50) -> dict[str, float]:
    await trace_queue.start_worker(process_queue_event)
    team = db.create_team_with_key(name="load-test-team", rpm=5000, routing_policy="fastest")
    api_key = team["api_key"]

    transport = httpx.ASGITransport(app=app)
    overheads_ms: list[float] = []
    total_latencies_ms: list[float] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async def _one_stream(idx: int) -> None:
            t0 = time.perf_counter()
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-No-Cache": "true"},
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": f"Stream load test message #{idx} for order ORD-1001"}],
                },
            ) as resp:
                assert resp.status_code == 200, f"Unexpected status {resp.status_code}"
                server_oh = float(resp.headers.get("X-Tomato-Overhead-Ms", "0.0"))
                t_first_byte = (time.perf_counter() - t0) * 1000.0
                chunks = []
                async for line in resp.aiter_lines():
                    if line:
                        chunks.append(line)
                total_ms = (time.perf_counter() - t0) * 1000.0
                overheads_ms.append(server_oh if server_oh > 0 else max(0.1, t_first_byte - 5.0))
                total_latencies_ms.append(total_ms)

        t_all = time.perf_counter()
        await asyncio.gather(*[_one_stream(i) for i in range(concurrency)])
        wall_ms = (time.perf_counter() - t_all) * 1000.0

    await trace_queue.drain()
    await trace_queue.stop_worker()

    overheads_ms.sort()
    total_latencies_ms.sort()
    p50_oh = overheads_ms[int(0.50 * (len(overheads_ms) - 1))]
    p95_oh = overheads_ms[int(0.95 * (len(overheads_ms) - 1))]
    p50_tot = total_latencies_ms[int(0.50 * (len(total_latencies_ms) - 1))]
    p95_tot = total_latencies_ms[int(0.95 * (len(total_latencies_ms) - 1))]

    results = {
        "concurrency": concurrency,
        "wall_time_ms": round(wall_ms, 2),
        "gateway_overhead_p50_ms": round(p50_oh, 2),
        "gateway_overhead_p95_ms": round(p95_oh, 2),
        "total_stream_p50_ms": round(p50_tot, 2),
        "total_stream_p95_ms": round(p95_tot, 2),
    }
    print("Load Test Results:", results)
    return results


if __name__ == "__main__":
    asyncio.run(run_load_test(50))
