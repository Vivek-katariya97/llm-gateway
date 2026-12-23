"""The HTTP API. Start it with: uvicorn gateway.main:create_app --factory"""

import json
import logging
import os
import secrets as crypto
import time
from contextlib import asynccontextmanager
from typing import Annotated, Optional

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.config import Config, Secrets, Target, load_config, load_secrets
from gateway.providers import Provider, ProviderError
from gateway.router import AllTargetsFailed, Router
from gateway.schemas import ChatRequest
from gateway.store import MemoryStore, RedisStore, Store, cache_key, check_rate_limit
from gateway.usage import UsageLog

log = logging.getLogger("gateway")


def count_tokens(usage: Optional[dict]) -> tuple[int, int]:
    """Output is total minus input where possible, because some providers leave
    billed thinking tokens out of completion_tokens."""
    usage = usage or {}
    prompt, completion = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    return prompt, max(completion, (usage.get("total_tokens") or 0) - prompt)


def make_store(redis_url: Optional[str]) -> Store:
    if not redis_url:
        log.warning("REDIS_URL is not set: cache and rate limits are kept in memory")
        return MemoryStore()
    from redis.asyncio import Redis

    return RedisStore(Redis.from_url(redis_url, decode_responses=True, socket_timeout=1, socket_connect_timeout=1))


def create_app(
    config: Optional[Config] = None,
    secrets: Optional[Secrets] = None,
    store: Optional[Store] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> FastAPI:
    load_dotenv()
    config = config or load_config(os.getenv("GATEWAY_CONFIG", "config.yaml"))
    secrets = secrets or load_secrets()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(transport=transport) as client:
            providers = {
                name: Provider(name, provider, key, client)
                for name, provider in config.providers.items()
                if (key := os.getenv(provider.api_key_env))
            }
            missing = sorted(set(config.providers) - set(providers))
            if missing:
                log.warning("No API key for: %s. They will be skipped.", ", ".join(missing))
            app.state.router = Router(config, providers)
            app.state.store = store or make_store(secrets.redis_url)
            app.state.usage = UsageLog(secrets.database)
            yield
            await app.state.store.close()
            app.state.usage.close()

    app = FastAPI(title="LLM Gateway", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def openai_style_error(request: Request, exc: HTTPException):
        return JSONResponse({"error": {"message": exc.detail}}, exc.status_code, headers=exc.headers)

    def client_name(authorization: Annotated[str, Header()] = "") -> str:
        scheme, _, given = authorization.partition(" ")
        for key, name in secrets.clients.items():
            if scheme.lower() == "bearer" and crypto.compare_digest(given.encode(), key.encode()):
                return name
        raise HTTPException(401, "Missing or invalid gateway API key")

    Client = Annotated[str, Depends(client_name)]

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(client: Client):
        return {"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "gateway", "targets": [t.id for t in targets]}
            for name, targets in config.routes.items()
        ]}

    @app.get("/v1/usage")
    def usage(client: Client, hours: Annotated[float, Query(gt=0, le=8760)] = 24):
        return app.state.usage.summary(client, time.time() - hours * 3600)

    async def enforce_rate_limit(client: str) -> dict:
        try:
            allowed, remaining, reset = await check_rate_limit(
                app.state.store, client, config.requests_per_minute, time.time()
            )
        except Exception:
            # Staying available matters more here than limiting perfectly during a Redis outage.
            log.exception("Rate limit check failed, allowing the request")
            return {}
        headers = {"X-RateLimit-Limit": str(config.requests_per_minute), "X-RateLimit-Remaining": str(remaining)}
        if not allowed:
            raise HTTPException(429, "Gateway rate limit reached", {**headers, "Retry-After": str(reset)})
        return headers

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, client: Client, cache_control: Annotated[str, Header()] = ""):
        started = time.perf_counter()
        if body.model not in config.routes:
            raise HTTPException(404, f"Unknown model '{body.model}'. Available: {', '.join(config.routes)}")
        headers = await enforce_rate_limit(client)
        payload = body.upstream_payload()

        def record(status: str, target: Optional[Target] = None, tokens=(0, 0), fallbacks: int = 0, **extra):
            app.state.usage.record(
                client=client, route=body.model, status=status, target=target.id if target else None,
                input_tokens=tokens[0], output_tokens=tokens[1], fallbacks=fallbacks,
                latency_ms=(time.perf_counter() - started) * 1000, **extra,
            )

        def upstream_failure(error: Exception) -> HTTPException:
            record("error")
            if isinstance(error, ProviderError):
                return HTTPException(error.status, str(error), headers)
            log.error("Route %s failed: %s", body.model, error)
            return HTTPException(503, f"No provider could answer: {error}", headers)

        if body.stream:
            try:
                target, chunks, fallbacks = await app.state.router.stream(body.model, payload)
            except (ProviderError, AllTargetsFailed) as e:
                raise upstream_failure(e)

            async def events():
                tokens, status = (0, 0), "cancelled"  # stays this way if the client disconnects
                try:
                    async for chunk in chunks:
                        if chunk.get("usage"):
                            tokens = count_tokens(chunk["usage"])
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    status = "ok"
                    yield "data: [DONE]\n\n"
                except ProviderError as e:
                    status = "error"
                    yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
                finally:
                    record(status, target, tokens, fallbacks, cost_usd=target.cost(*tokens))
                    await chunks.aclose()

            headers |= {"X-Gateway-Target": target.id, "X-Gateway-Fallbacks": str(fallbacks),
                        "X-Gateway-Cache": "off", "Cache-Control": "no-cache"}
            return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

        # Only temperature 0 asks for a repeatable answer, so only that is safe to reuse.
        use_cache = body.temperature == 0 and "no-store" not in cache_control.lower()
        key = cache_key(client, body.model, payload)
        if use_cache:
            try:
                hit = await app.state.store.get(key)
            except Exception:
                log.exception("Cache read failed")
                hit = None
            if hit:
                saved = json.loads(hit)
                record("cached", saved_usd=saved["cost"])
                return JSONResponse(saved["body"], headers={
                    **headers, "X-Gateway-Target": saved["target"], "X-Gateway-Cache": "hit",
                })

        try:
            target, answer, fallbacks = await app.state.router.complete(body.model, payload)
        except (ProviderError, AllTargetsFailed) as e:
            raise upstream_failure(e)

        tokens = count_tokens(answer.get("usage"))
        cost = target.cost(*tokens)
        record("ok", target, tokens, fallbacks, cost_usd=cost)
        if use_cache:
            try:
                await app.state.store.set(
                    key, json.dumps({"body": answer, "target": target.id, "cost": cost}), config.cache_ttl_seconds
                )
            except Exception:
                log.exception("Cache write failed")
        return JSONResponse(answer, headers={
            **headers, "X-Gateway-Target": target.id, "X-Gateway-Fallbacks": str(fallbacks),
            "X-Gateway-Cache": "miss" if use_cache else "off",
        })

    return app
