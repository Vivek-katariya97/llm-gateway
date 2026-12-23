"""Send one tiny request to every configured model, to check keys and model names.

    python -m scripts.check_providers
"""

import asyncio
import os
import sys
import time

import httpx
from dotenv import load_dotenv

from gateway.config import load_config
from gateway.providers import Provider, ProviderError


async def main() -> int:
    load_dotenv()
    config = load_config(os.getenv("GATEWAY_CONFIG", "config.yaml"))
    targets = {t.id: t for route in config.routes.values() for t in route}
    failures = 0
    async with httpx.AsyncClient() as client:
        for target in targets.values():
            provider = config.providers[target.provider]
            key = os.getenv(provider.api_key_env)
            if not key:
                print(f"SKIP  {target.id}: {provider.api_key_env} is not set")
                failures += 1
                continue
            started = time.perf_counter()
            try:
                body = await Provider(target.provider, provider, key, client).complete(
                    target.model, {"messages": [{"role": "user", "content": "Reply with the word ready."}]}
                )
                answer = (body["choices"][0]["message"].get("content") or "").strip()[:40]
                print(f"OK    {target.id}: {answer!r} in {time.perf_counter() - started:.1f}s")
            except ProviderError as e:
                print(f"FAIL  {target.id}: {e}")
                failures += 1
    return min(failures, 1)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
