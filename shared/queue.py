"""Async event queue decoupling the gateway hot path from trace persistence & shadow traffic."""

import asyncio
from typing import Any, Awaitable, Callable


class AsyncEventQueue:
    """Non-blocking in-process async queue (Redis Streams drop-in interface)."""

    def __init__(self, maxsize: int = 10000):
        self._maxsize = maxsize
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker_task: asyncio.Task | None = None
        self._running = False

    def _ensure_queue(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        if self._queue is None or self._loop is not loop:
            self._queue = asyncio.Queue(maxsize=self._maxsize)
            self._loop = loop
        return self._queue

    def publish_nowait(self, event: dict[str, Any]) -> bool:
        """Enqueue without awaiting so the gateway hot path never blocks."""
        try:
            q = self._ensure_queue()
            q.put_nowait(event)
            return True
        except (asyncio.QueueFull, RuntimeError):
            return False

    async def start_worker(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        if self._running and self._loop is asyncio.get_running_loop():
            return
        q = self._ensure_queue()
        self._running = True

        async def _loop():
            while self._running or not q.empty():
                try:
                    event = await asyncio.wait_for(q.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                try:
                    await handler(event)
                except Exception:
                    pass
                finally:
                    q.task_done()

        self._worker_task = asyncio.create_task(_loop())

    async def stop_worker(self) -> None:
        self._running = False
        if self._worker_task:
            await self._worker_task
            self._worker_task = None

    async def drain(self) -> None:
        """Wait until all currently queued events are processed (useful in tests)."""
        if self._queue is not None and self._loop is asyncio.get_running_loop():
            await self._queue.join()

    def qsize(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0


trace_queue = AsyncEventQueue()
