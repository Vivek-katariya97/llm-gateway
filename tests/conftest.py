import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.config import Config, Secrets
from gateway.main import create_app
from gateway.store import MemoryStore, RedisStore

ANSWER = {
    "id": "1", "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
}


def sse(*chunks, done=True):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return httpx.Response(200, text="".join(lines) + ("data: [DONE]\n\n" if done else ""))


class FakeProviders:
    """Stands in for the internet. Set .primary or .backup to a response, an exception or a function."""

    def __init__(self):
        self.primary = self.backup = httpx.Response(200, json=ANSWER)
        self.calls = []

    def __call__(self, request: httpx.Request):
        name = request.url.host.split(".")[0]
        self.calls.append((name, json.loads(request.content), request.headers["authorization"]))
        reply = getattr(self, name)
        if isinstance(reply, Exception):
            raise reply
        # Rebuilt each time because a response body can only be read once.
        return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)

    @property
    def names(self):
        return [name for name, _, _ in self.calls]


@pytest.fixture
def upstream():
    return FakeProviders()


@pytest.fixture
def config():
    return Config.model_validate({
        "providers": {
            "primary": {"base_url": "https://primary.test/v1", "api_key_env": "PRIMARY_KEY"},
            "backup": {"base_url": "https://backup.test/v1/", "api_key_env": "BACKUP_KEY"},
        },
        "routes": {"fast": [
            {"provider": "primary", "model": "small", "input_price": 1, "output_price": 2},
            {"provider": "backup", "model": "other", "input_price": 10, "output_price": 20},
        ]},
        "requests_per_minute": 20,
    })


@pytest.fixture(params=["memory", "redis"])
def store(request):
    """Every API test runs against both storage backends."""
    if request.param == "memory":
        return MemoryStore()
    return RedisStore(fakeredis.FakeAsyncRedis(decode_responses=True))


@pytest.fixture
def client(config, store, upstream, tmp_path, monkeypatch):
    monkeypatch.setenv("PRIMARY_KEY", "p-secret")
    monkeypatch.setenv("BACKUP_KEY", "b-secret")
    secrets = Secrets(clients={"key-a": "alice", "key-b": "bob"}, database=str(tmp_path / "usage.db"))
    app = create_app(config, secrets, store, httpx.MockTransport(upstream))
    with TestClient(app, headers={"Authorization": "Bearer key-a"}) as c:
        yield c
