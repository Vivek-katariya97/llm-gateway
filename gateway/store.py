"""Shared cache and rate limits: Redis in production, memory for local use."""

import hashlib
import json
import time
from typing import Optional, Protocol, Tuple


class Store(Protocol):
    async def get(self, key: str) -> Optional[str]: ...
    async def set(self, key: str, value: str, ttl: int) -> None: ...
    async def increment(self, key: str, ttl: int) -> int: ...
    async def close(self) -> None: ...


class RedisStore:
    def __init__(self, redis):
        self.redis = redis

    async def get(self, key):
        return await self.redis.get(key)

    async def set(self, key, value, ttl):
        await self.redis.set(key, value, ex=ttl)

    async def increment(self, key, ttl):
        # One transaction, so a crash cannot leave a counter that never expires.
        async with self.redis.pipeline(transaction=True) as pipe:
            count, _ = await pipe.incr(key).expire(key, ttl).execute()
        return count

    async def close(self):
        await self.redis.aclose()


class MemoryStore:
    """Single process only: each worker would have its own cache and limits."""

    MAX_ITEMS = 10_000

    def __init__(self, clock=time.time):
        self.clock = clock
        self._items = {}

    async def get(self, key):
        value, expires = self._items.get(key, (None, 0))
        return value if expires > self.clock() else None

    async def set(self, key, value, ttl):
        now = self.clock()
        if len(self._items) >= self.MAX_ITEMS:
            self._items = {k: v for k, v in self._items.items() if v[1] > now}
            while len(self._items) >= self.MAX_ITEMS:
                self._items.pop(next(iter(self._items)))
        self._items[key] = (value, now + ttl)

    async def increment(self, key, ttl):
        count = int(await self.get(key) or 0) + 1
        await self.set(key, str(count), ttl)
        return count

    async def close(self):
        pass


def cache_key(client: str, route: str, payload: dict) -> str:
    """Includes the client, so one client never receives an answer generated for another."""
    raw = json.dumps([client, route, payload], sort_keys=True, ensure_ascii=False)
    return "cache:" + hashlib.sha256(raw.encode()).hexdigest()


async def check_rate_limit(store: Store, client: str, limit: int, now: float) -> Tuple[bool, int, int]:
    """Fixed one-minute windows. Returns (allowed, remaining, seconds until reset)."""
    window = int(now // 60)
    count = await store.increment(f"rate:{client}:{window}", 120)
    return count <= limit, max(limit - count, 0), 60 - int(now % 60)
