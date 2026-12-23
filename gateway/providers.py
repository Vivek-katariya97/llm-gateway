"""Call any provider that speaks the OpenAI chat completions format."""

import json
from typing import AsyncIterator, Optional

import httpx

from gateway.config import ProviderConfig

# Problems with this provider or our account there, where another provider may still succeed.
# 401/403/404 are included because a bad key or retired model should not take the route down.
FALLBACK_STATUSES = {401, 403, 404, 408, 409, 429, 500, 502, 503, 504, 529}


class ProviderError(Exception):
    def __init__(self, message: str, status: int = 502, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

    @property
    def can_fall_back(self) -> bool:
        return self.status in FALLBACK_STATUSES


def add_thought_signatures(payload: dict) -> dict:
    """Gemini rejects earlier tool calls without its signature. They have none when another
    provider made the call or the client library dropped it, so send the placeholder Google accepts instead."""
    placeholder = {"google": {"thought_signature": "skip_thought_signature_validator"}}
    messages = [
        {**m, "tool_calls": [{"extra_content": placeholder, **call} for call in m["tool_calls"]]}
        if m.get("tool_calls") else m
        for m in payload["messages"]
    ]
    return {**payload, "messages": messages}


class Provider:
    def __init__(self, name: str, config: ProviderConfig, api_key: str, client: httpx.AsyncClient):
        self.name = name
        self.url = config.base_url.rstrip("/") + "/chat/completions"
        self.timeout = httpx.Timeout(config.timeout_seconds, connect=5)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client
        self._prepare = add_thought_signatures if config.needs_thought_signature else lambda payload: payload

    async def complete(self, model: str, payload: dict) -> dict:
        try:
            response = await self._client.post(
                self.url, json={**self._prepare(payload), "model": model}, headers=self._headers, timeout=self.timeout
            )
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e
        self._check(response)
        try:
            body = response.json()
            body["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"{self.name}: unexpected response") from e
        return body

    async def stream(self, model: str, payload: dict) -> AsyncIterator[dict]:
        """Yield parsed chunks. The last one usually carries token usage."""
        body = {**self._prepare(payload), "model": model, "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self._client.stream(
                "POST", self.url, json=body, headers=self._headers, timeout=self.timeout
            ) as response:
                if response.is_error:
                    await response.aread()
                self._check(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise ProviderError(f"{self.name}: error during stream")
                    yield chunk
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e
        except json.JSONDecodeError as e:
            raise ProviderError(f"{self.name}: unexpected response") from e

    def _check(self, response: httpx.Response):
        if not response.is_error:
            return
        try:
            retry_after = float(response.headers.get("retry-after", ""))
        except ValueError:
            retry_after = None
        status = response.status_code
        if status == 400 and "api key" in response.text.lower():
            status = 401  # Gemini reports an invalid key as a bad request
        # Provider bodies can contain account details, so only bad-request text is passed on.
        detail = response.text[:300] if status in (400, 413, 422) else "request failed"
        raise ProviderError(f"{self.name} returned {status}: {detail}", status, retry_after)
