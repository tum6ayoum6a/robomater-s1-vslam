"""Bounded single-consumer streams. Slow consumers drop the oldest sample."""

import asyncio
from collections import deque
from typing import Generic, TypeVar

from .errors import ConnectionClosed


class _EndOfStream(ConnectionClosed):
    pass


T = TypeVar("T")


class SampleStream(Generic[T]):
    def __init__(self, capacity: int = 100):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be positive")
        self._items: deque[T] = deque()
        self._capacity = capacity
        self._ready = asyncio.Event()
        self._closed = False
        self._error: Exception | None = None
        self.dropped = 0
        self.received = 0

    def publish(self, item: T) -> None:
        if self._closed:
            return
        if len(self._items) >= self._capacity:
            self._items.popleft()
            self.dropped += 1
        self._items.append(item)
        self.received += 1
        self._ready.set()

    def finish(self, error: Exception | None = None) -> None:
        self._closed = True
        self._error = error
        self._ready.set()

    async def get(self, timeout: float | None = None) -> T:
        async with asyncio.timeout(timeout):
            while not self._items:
                if self._closed:
                    if self._error:
                        raise self._error
                    raise _EndOfStream("Stream closed")
                self._ready.clear()
                await self._ready.wait()
            return self._items.popleft()

    def __aiter__(self):
        return self

    async def __anext__(self) -> T:
        try:
            return await self.get()
        except _EndOfStream:
            raise StopAsyncIteration from None
