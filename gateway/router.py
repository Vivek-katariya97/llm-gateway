"""Try a route's targets in order, skipping ones that have been failing."""

import time
from typing import AsyncIterator, Callable, Dict, List, Tuple

from gateway.config import Config, Target
from gateway.providers import Provider, ProviderError


class CircuitBreaker:
    """Rest a target after repeated failures, or straight away when it says how long to wait."""

    def __init__(self, failures: int, cooldown: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.cooldown, self.clock = failures, cooldown, clock
        self._failures: Dict[str, int] = {}
        self._resting_until: Dict[str, float] = {}

    def available(self, target: str) -> bool:
        return self.clock() >= self._resting_until.get(target, 0)

    def success(self, target: str):
        self._failures.pop(target, None)
        self._resting_until.pop(target, None)

    def failure(self, target: str, retry_after: float | None = None):
        self._failures[target] = self._failures.get(target, 0) + 1
        if retry_after or self._failures[target] >= self.limit:
            self._resting_until[target] = self.clock() + min(retry_after or self.cooldown, 3600)


class AllTargetsFailed(Exception):
    def __init__(self, errors: List[str]):
        super().__init__("; ".join(errors) or "no API key is set for any provider on this route")


class Router:
    def __init__(self, config: Config, providers: Dict[str, Provider]):
        self.routes = config.routes
        self.providers = providers
        self.breaker = CircuitBreaker(config.failures_before_cooldown, config.cooldown_seconds)

    def _targets(self, route: str) -> List[Target]:
        configured = [t for t in self.routes[route] if t.provider in self.providers]
        # If everything is resting, trying anyway is better than failing for certain.
        return [t for t in configured if self.breaker.available(t.id)] or configured

    async def complete(self, route: str, payload: dict) -> Tuple[Target, dict, int]:
        """Returns the target used, its response, and how many targets failed first."""
        errors = []
        for target in self._targets(route):
            try:
                body = await self.providers[target.provider].complete(target.model, payload)
            except ProviderError as e:
                self._record(target, e)
                errors.append(str(e))
                continue
            self.breaker.success(target.id)
            return target, body, len(errors)
        raise AllTargetsFailed(errors)

    async def stream(self, route: str, payload: dict) -> Tuple[Target, AsyncIterator[dict], int]:
        """Falls back only until the first chunk arrives. After that the client has
        partial text, and switching models mid-answer would corrupt it."""
        errors = []
        for target in self._targets(route):
            chunks = self.providers[target.provider].stream(target.model, payload)
            try:
                first = await anext(chunks)
            except StopAsyncIteration:
                error = ProviderError(f"{target.provider}: empty stream")
                self._record(target, error)
                errors.append(str(error))
                continue
            except ProviderError as e:
                self._record(target, e)
                errors.append(str(e))
                continue
            return target, self._rest(target, first, chunks), len(errors)
        raise AllTargetsFailed(errors)

    async def _rest(self, target: Target, first: dict, chunks: AsyncIterator[dict]) -> AsyncIterator[dict]:
        try:
            yield first
            async for chunk in chunks:
                yield chunk
            self.breaker.success(target.id)
        except ProviderError as e:
            self.breaker.failure(target.id, e.retry_after)
            raise
        finally:
            await chunks.aclose()  # closes the provider connection if the client disconnects

    def _record(self, target: Target, error: ProviderError):
        if not error.can_fall_back:
            raise error  # the request itself is bad, so other providers would reject it too
        self.breaker.failure(target.id, error.retry_after)
