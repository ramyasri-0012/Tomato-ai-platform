"""Combined FastAPI entrypoint for the Vercel deployment."""

import os
import tempfile
from contextlib import asynccontextmanager

os.environ.setdefault(
    "DATABASE_PATH",
    os.path.join(tempfile.gettempdir(), "tomato_platform.db"),
)

from fastapi import FastAPI

from control_plane.app import app as control_plane_app
from gateway.app import app as gateway_app
from gateway.trace_worker import process_queue_event
from shared.queue import trace_queue


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await trace_queue.start_worker(process_queue_event)
    yield
    await trace_queue.stop_worker()


app = FastAPI(
    title="Tomato AI Platform",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(control_plane_app.router)
app.include_router(gateway_app.router)
