import httpx
import pytest

from gateway.providers import add_thought_signatures
from tests.conftest import ANSWER, sse

CHAT = "/v1/chat/completions"


def ask(**extra):
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


def usage(client):
    return client.get("/v1/usage").json()["total"]


def test_forwards_request_and_hides_provider_details(client, upstream):
    resp = client.post(CHAT, json=ask(max_tokens=5, tools=[]))
    assert resp.status_code == 200 and resp.json() == ANSWER
    assert resp.headers["x-gateway-target"] == "primary/small"
    name, sent, auth = upstream.calls[0]
    assert sent == {"model": "small", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "tools": []}
    assert auth == "Bearer p-secret"  # the provider's key, never the client's


@pytest.mark.parametrize("header", ["", "Bearer wrong", "Basic key-a", "Bearer "])
def test_rejects_bad_keys(client, upstream, header):
    assert client.post(CHAT, json=ask(), headers={"Authorization": header}).status_code == 401
    assert upstream.calls == []


def test_rejects_unknown_model_and_empty_messages(client):
    resp = client.post(CHAT, json=ask(model="nope"))
    assert resp.status_code == 404 and "fast" in resp.json()["error"]["message"]
    assert client.post(CHAT, json=ask(messages=[])).status_code == 422


@pytest.mark.parametrize("failure", [
    httpx.Response(500), httpx.Response(429), httpx.Response(401), httpx.Response(404),
    httpx.Response(400, json={"error": {"message": "API key not valid"}}),
    httpx.Response(200, text="<html>not json</html>"), httpx.Response(200, json={"choices": []}),
    httpx.ReadTimeout("slow"), httpx.ConnectError("down"),
])
def test_falls_back_when_a_provider_fails(client, upstream, failure):
    upstream.primary = failure
    resp = client.post(CHAT, json=ask())
    assert resp.status_code == 200
    assert resp.headers["x-gateway-target"] == "backup/other"
    assert resp.headers["x-gateway-fallbacks"] == "1"
    assert usage(client)["rescued_by_fallback"] == 1


def test_bad_request_is_returned_without_fallback(client, upstream):
    upstream.primary = httpx.Response(400, text="max_tokens is too large")
    resp = client.post(CHAT, json=ask())
    assert resp.status_code == 400 and "max_tokens" in resp.json()["error"]["message"]
    assert upstream.names == ["primary"]


def test_reports_when_every_provider_fails(client, upstream):
    upstream.primary = httpx.Response(500, text="org_secret_123")
    upstream.backup = httpx.Response(503)
    resp = client.post(CHAT, json=ask())
    assert resp.status_code == 503
    assert "org_secret_123" not in resp.text
    assert usage(client)["errors"] == 1


def test_stops_calling_a_failing_provider(client, upstream):
    upstream.primary = httpx.Response(500)
    for _ in range(5):
        assert client.post(CHAT, json=ask()).status_code == 200
    assert upstream.names.count("primary") == 3


def test_retry_after_rests_a_provider_immediately(client, upstream):
    upstream.primary = httpx.Response(429, headers={"Retry-After": "60"})
    client.post(CHAT, json=ask())
    client.post(CHAT, json=ask())
    assert upstream.names == ["primary", "backup", "backup"]


def test_cache_reuses_only_repeatable_requests(client, upstream):
    first = client.post(CHAT, json=ask(temperature=0))
    second = client.post(CHAT, json=ask(temperature=0))
    assert [r.headers["x-gateway-cache"] for r in (first, second)] == ["miss", "hit"]
    assert second.json() == first.json() and len(upstream.calls) == 1

    client.post(CHAT, json=ask(temperature=0, max_tokens=9))
    client.post(CHAT, json=ask(temperature=0), headers={"Cache-Control": "no-store"})
    client.post(CHAT, json=ask())
    client.post(CHAT, json=ask())
    assert len(upstream.calls) == 5

    total = usage(client)
    assert total["cache_hits"] == 1
    assert total["saved_usd"] == pytest.approx(0.0002)  # 100 * $1 + 50 * $2, per million


def test_clients_do_not_share_cache_or_usage(client, upstream):
    bob = {"Authorization": "Bearer key-b"}
    client.post(CHAT, json=ask(temperature=0))
    assert client.post(CHAT, json=ask(temperature=0), headers=bob).headers["x-gateway-cache"] == "miss"
    assert client.get("/v1/usage", headers=bob).json()["total"]["requests"] == 1


def test_rate_limit_is_per_client(client, monkeypatch):
    now = [1_000_000 * 60 + 15]
    monkeypatch.setattr("gateway.main.time.time", lambda: now[0])
    responses = [client.post(CHAT, json=ask()) for _ in range(21)]
    assert [r.status_code for r in responses] == [200] * 20 + [429]
    assert responses[-1].headers["retry-after"] == "45"
    assert client.post(CHAT, json=ask(), headers={"Authorization": "Bearer key-b"}).status_code == 200
    now[0] += 45
    assert client.post(CHAT, json=ask()).status_code == 200


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls_can_move_to_gemini(client, upstream, stream):
    client.app.state.router.providers["backup"]._prepare = add_thought_signatures
    upstream.primary = httpx.Response(500)
    upstream.backup = sse({"choices": []}) if stream else upstream.backup
    signed = {"id": "b", "extra_content": {"google": {"thought_signature": "real"}}}
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, signed]}]
    assert client.post(CHAT, json=ask(stream=stream, messages=history)).status_code == 200
    first, second = (sent["messages"][1]["tool_calls"] for _, sent, _ in upstream.calls)
    assert first == [{"id": "a"}, signed]  # other providers get the conversation unchanged
    assert second[0]["extra_content"]["google"]["thought_signature"] and second[1] == signed


def test_counts_hidden_thinking_tokens(client, upstream):
    upstream.primary = httpx.Response(200, json={
        **ANSWER, "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 450},
    })
    client.post(CHAT, json=ask())
    total = usage(client)
    assert total["output_tokens"] == 350
    assert total["cost_usd"] == pytest.approx(0.0008)


def test_stream_passes_chunks_and_records_usage(client, upstream):
    upstream.primary = sse({"choices": [{"delta": {"content": "hé"}}]}, {"choices": [], "usage": ANSWER["usage"]})
    resp = client.post(CHAT, json=ask(stream=True))
    assert "hé" in resp.text and resp.text.endswith("data: [DONE]\n\n")
    assert upstream.calls[0][1]["stream_options"] == {"include_usage": True}
    assert usage(client)["output_tokens"] == 50


@pytest.mark.parametrize("failure", [httpx.Response(500), httpx.ConnectError("down"), sse()])
def test_stream_falls_back_before_the_first_chunk(client, upstream, failure):
    upstream.primary, upstream.backup = failure, sse({"choices": [{"delta": {"content": "saved"}}]})
    resp = client.post(CHAT, json=ask(stream=True))
    assert "saved" in resp.text and resp.headers["x-gateway-target"] == "backup/other"


def test_stream_failure_midway_is_reported_not_switched(client, upstream):
    upstream.primary = sse({"choices": [{"delta": {"content": "partial"}}]}, {"error": {"message": "boom"}})
    resp = client.post(CHAT, json=ask(stream=True))
    assert "partial" in resp.text and '"error"' in resp.text and "[DONE]" not in resp.text
    assert upstream.names == ["primary"]
    assert usage(client)["errors"] == 1
