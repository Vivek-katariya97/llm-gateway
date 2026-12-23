# LLM Gateway

[![CI](https://github.com/Vivek-katariya97/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-katariya97/llm-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

One OpenAI-compatible API in front of several LLM providers. When a provider is down, rate-limited or has retired a model, requests move to the next one automatically. It also caches repeatable answers, limits each client and tracks what everything costs.

I built it after a retired model and a daily request limit each broke one of my other projects.

## How it works

```mermaid
flowchart LR
    A[Your app<br/>OpenAI format] --> B[Check key]
    B --> C{Rate limit<br/>per client}
    C -- over --> X[429 + Retry-After]
    C -- ok --> D{Cached?}
    D -- hit --> Y[Answer, no<br/>provider call]
    D -- miss --> E[Router]
    E --> F[Groq]
    E -. if it fails .-> G[Gemini]
    F & G --> H[Record tokens,<br/>cost, latency]
    H --> I[Answer]
    R[(Redis)] --- C
    R --- D
```

## Use it

Any OpenAI client works. Change the base URL and ask for a route instead of a model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-gateway-key")
answer = client.chat.completions.create(
    model="fast",
    messages=[{"role": "user", "content": "Explain RAG in one sentence."}],
)
```

Response headers show what happened: `X-Gateway-Target` (the model that answered), `X-Gateway-Fallbacks` and `X-Gateway-Cache`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat, with or without streaming |
| `GET` | `/v1/models` | Available routes and the models behind them |
| `GET` | `/v1/usage?hours=24` | Your requests, tokens, cost, savings and latency |
| `GET` | `/health` | Health check |

## Key design decisions

- **Fall back only when it can help.** Timeouts, rate limits, server errors, bad keys and missing models move to the next provider. An invalid request is returned straight away, because every provider would reject it.
- **Failing providers get a rest.** After 3 failures, or as soon as a provider sends `Retry-After`, it is skipped for a while, so users do not wait on something that is known to be down.
- **Streams never switch models midway.** Fallback works until the first chunk arrives. After that, the client gets an error rather than half of one answer joined to half of another.
- **Tool calls survive a switch to Gemini.** Gemini rejects a conversation whose earlier tool calls lack its own signature, so a fallback in the middle of an agent's task would fail. The gateway fills in a placeholder. I found this by testing live.
- **Only `temperature: 0` is cached.** Other requests are asking for variety. Cache entries are also separate for each client, so one client's answer never reaches another.
- **Redis problems do not cause an outage.** Requests continue without caching or limits, and the error is logged. The trade-off is that limits are not enforced during that time.
- **Prompts are not logged.** Usage records hold tokens, cost and timing only. Cached answers do stay in Redis until they expire.

## Performance

Measured on a laptop (Intel i3-1115G4, 8 GB RAM) with a fake provider that always takes 200 ms. 300 requests, 10 at a time, with the in-memory store:

| Path | Median | p95 | Requests/s |
|---|---|---|---|
| Provider directly | 215 ms | 258 ms | 44 |
| Through the gateway | 224 ms | 267 ms | 43 |
| Gateway cache hit | 63 ms | 80 ms | 162 |

The gateway adds about 9 ms at the median. The client, gateway and fake provider all share the same laptop, so a separate server should do better. Reproduce it with `python -m scripts.benchmark`; no API keys are needed.

## Checked with live providers

Tested in December 2026 with Groq (`openai/gpt-oss-20b`) and Gemini (`gemini-3.5-flash-lite`): normal and streamed answers, fallback in both directions with a deliberately invalid key, and a tool call started on one provider and finished on the other. `gemini-3.8-flash` returned 503 (unavailable) when I tried it, so that model is not confirmed yet.

## Run it

```bash
cp .env.example .env      # add your provider keys and choose a gateway key
docker compose up --build
```

Without Docker or Redis:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn gateway.main:create_app --factory
```

Check your keys and model names with one small request to each model:

```bash
python -m scripts.check_providers
```

Providers, routes, prices and limits are in [`config.yaml`](config.yaml). Any provider with an OpenAI-compatible API can be added there without changing code.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests use fake providers, so they need no keys. The API tests run against both the in-memory and Redis stores and cover fallback, streaming, caching, rate limits, cost tracking and Redis failures. CI also starts the full Docker setup.

## Project structure

```
├── gateway/
│   ├── main.py        # API endpoints
│   ├── router.py      # fallback and circuit breaker
│   ├── providers.py   # calls to OpenAI-compatible providers
│   ├── store.py       # cache and rate limits (Redis or memory)
│   ├── usage.py       # usage and cost log (SQLite)
│   └── config.py      # config.yaml and environment
├── scripts/           # key check and benchmark
├── tests/
├── config.yaml
└── docker-compose.yml
```

## Limitations
- Costs use the list prices in `config.yaml`, which have to be updated by hand.
- The cache needs an exact match. It does not recognise the same question in different words.
- Streamed answers are not cached.
- Rate limits use one-minute windows, so a client can briefly send up to twice the limit across a boundary.
- Usage is stored in SQLite, which suits one server. Several would need PostgreSQL.

## Roadmap
- [ ] Semantic caching for similar questions
- [ ] Spending limits per client
- [ ] Dashboard for usage and latency

## License
MIT
