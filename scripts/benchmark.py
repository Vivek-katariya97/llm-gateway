"""Measure what the gateway adds, using a local fake provider with a fixed delay.

    python -m scripts.benchmark

No API keys or quota are used. Results depend on the machine.
"""

import asyncio
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI

DELAY = 0.2
ANSWER = {
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
}

fake_provider = FastAPI()


@fake_provider.post("/v1/chat/completions")
async def fake_chat():
    await asyncio.sleep(DELAY)
    return ANSWER


@fake_provider.get("/health")
async def fake_health():
    return {}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def measure(client, url, bodies, concurrency):
    gate, times = asyncio.Semaphore(concurrency), []

    async def one(body):
        async with gate:
            start = time.perf_counter()
            (await client.post(url + "/v1/chat/completions", json=body)).raise_for_status()
            times.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(one(b) for b in bodies))
    elapsed = time.perf_counter() - start
    return statistics.median(times), statistics.quantiles(times, n=20)[18], len(bodies) / elapsed


async def run(provider_url, gateway_url):
    def bodies(n, same=False):
        return [{"model": "bench", "temperature": 0,
                 "messages": [{"role": "user", "content": "same" if same else f"question {i}"}]} for i in range(n)]

    limits = httpx.Limits(max_connections=50)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer bench"}, limits=limits, timeout=30) as client:
        for url in (provider_url, gateway_url):
            for _ in range(100):
                try:
                    if (await client.get(url + "/health")).is_success:
                        break
                except httpx.HTTPError:
                    await asyncio.sleep(0.1)
            else:
                raise RuntimeError(f"{url} did not start")
        await measure(client, gateway_url, bodies(2, same=True), 1)  # fills the cache

        print(f"Fake provider delay: {DELAY * 1000:.0f} ms. 300 requests, 10 at a time.\n")
        print("| Path | Median | p95 | Requests/s |\n|---|---|---|---|")
        for label, url, requests in [
            ("Provider directly", provider_url, bodies(300)),
            ("Through the gateway", gateway_url, bodies(300)),
            ("Gateway cache hit", gateway_url, bodies(300, same=True)),
        ]:
            median, p95, rate = await measure(client, url, requests, 10)
            print(f"| {label} | {median:.0f} ms | {p95:.0f} ms | {rate:.0f} |")


def main():
    provider_port, gateway_port = free_port(), free_port()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config = Path(folder) / "config.yaml"
        config.write_text(yaml.safe_dump({
            "providers": {"fake": {"base_url": f"http://127.0.0.1:{provider_port}/v1", "api_key_env": "FAKE_KEY"}},
            "routes": {"bench": [{"provider": "fake", "model": "fake", "input_price": 1, "output_price": 1}]},
            "requests_per_minute": 1_000_000,
        }))
        env = {**os.environ, "GATEWAY_CONFIG": str(config), "FAKE_KEY": "x", "GATEWAY_API_KEYS": "bench:bench",
               "USAGE_DB": str(Path(folder) / "usage.db"), "REDIS_URL": ""}
        command = [sys.executable, "-m", "uvicorn", "--log-level", "warning", "--port"]
        servers = [
            subprocess.Popen([*command, str(provider_port), "scripts.benchmark:fake_provider"], env=env),
            subprocess.Popen([*command, str(gateway_port), "--factory", "gateway.main:create_app"], env=env),
        ]
        try:
            asyncio.run(run(f"http://127.0.0.1:{provider_port}", f"http://127.0.0.1:{gateway_port}"))
        finally:
            for server in servers:
                server.terminate()
            for server in servers:
                server.wait(timeout=10)


if __name__ == "__main__":
    main()
