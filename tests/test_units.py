import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.config import Config, Secrets, load_config, load_secrets
from gateway.main import create_app
from gateway.router import CircuitBreaker
from gateway.store import MemoryStore, check_rate_limit


def test_shipped_config_is_valid():
    assert set(load_config("config.yaml").routes) == {"fast", "smart"}


def test_config_rejects_unknown_provider():
    with pytest.raises(ValueError, match="unknown provider"):
        Config.model_validate({"providers": {}, "routes": {
            "x": [{"provider": "nope", "model": "m", "input_price": 0, "output_price": 0}]}})


def test_gateway_keys_are_required(monkeypatch):
    monkeypatch.setenv("GATEWAY_API_KEYS", "alice:one, bob:two")
    assert load_secrets().clients == {"one": "alice", "two": "bob"}
    for bad in ("", "just-a-key"):
        monkeypatch.setenv("GATEWAY_API_KEYS", bad)
        with pytest.raises(ValueError):
            load_secrets()


def test_circuit_breaker_recovers_after_cooldown():
    now = [0.0]
    breaker = CircuitBreaker(failures=2, cooldown=30, clock=lambda: now[0])
    breaker.failure("t")
    assert breaker.available("t")
    breaker.failure("t")
    assert not breaker.available("t")
    now[0] = 31
    assert breaker.available("t")
    breaker.success("t")
    breaker.failure("t")
    assert breaker.available("t")


def test_rate_limit_window_resets():
    async def run():
        store = MemoryStore(clock=lambda: 0)
        first = [await check_rate_limit(store, "a", 2, now=30) for _ in range(3)]
        assert [allowed for allowed, _, _ in first] == [True, True, False]
        assert first[0][1:] == (1, 30)
        assert (await check_rate_limit(store, "a", 2, now=61))[0]
    asyncio.run(run())


def test_memory_store_expires_and_stays_bounded():
    async def run():
        now = [0.0]
        store = MemoryStore(clock=lambda: now[0])
        store.MAX_ITEMS = 3
        for i in range(5):
            await store.set(str(i), "v", 10)
        assert len(store._items) == 3 and await store.get("4") == "v"
        now[0] = 11
        assert await store.get("4") is None
    asyncio.run(run())


def test_works_when_redis_is_down(config, upstream, tmp_path, monkeypatch):
    class Broken(MemoryStore):
        async def get(self, key):
            raise ConnectionError
        set = increment = get

    monkeypatch.setenv("PRIMARY_KEY", "x")
    app = create_app(config, Secrets(clients={"k": "a"}, database=str(tmp_path / "u.db")), Broken(),
                     httpx.MockTransport(upstream))
    with TestClient(app, headers={"Authorization": "Bearer k"}) as client:
        body = {"model": "fast", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
        assert client.post("/v1/chat/completions", json=body).status_code == 200


def test_explains_when_no_provider_has_a_key(config, upstream, tmp_path, monkeypatch):
    monkeypatch.delenv("PRIMARY_KEY", raising=False)
    monkeypatch.delenv("BACKUP_KEY", raising=False)
    app = create_app(config, Secrets(clients={"k": "a"}, database=str(tmp_path / "u.db")), MemoryStore(),
                     httpx.MockTransport(upstream))
    with TestClient(app, headers={"Authorization": "Bearer k"}) as client:
        resp = client.post("/v1/chat/completions",
                           json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 503 and "no API key" in resp.json()["error"]["message"]
