"""Launches both Tomato AI Gateway (port 8000) and Control Plane + Admin UI (port 8001)."""

import asyncio
import os
import sys

import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.config import settings


async def main() -> None:
    gw_config = uvicorn.Config("gateway.app:app", host=settings.GATEWAY_HOST, port=settings.GATEWAY_PORT, log_level="info")
    cp_config = uvicorn.Config("control_plane.app:app", host=settings.GATEWAY_HOST, port=settings.CONTROL_PLANE_PORT, log_level="info")

    gw_server = uvicorn.Server(gw_config)
    cp_server = uvicorn.Server(cp_config)

    print(f"Starting Tomato AI Gateway on http://localhost:{settings.GATEWAY_PORT}")
    print(f"Starting Tomato Control Plane + Admin UI on http://localhost:{settings.CONTROL_PLANE_PORT}")
    await asyncio.gather(gw_server.serve(), cp_server.serve())


if __name__ == "__main__":
    asyncio.run(main())
