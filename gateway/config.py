"""Load providers and routes from config.yaml, and secrets from the environment."""

import os
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str
    timeout_seconds: float = 60
    needs_thought_signature: bool = False


class Target(BaseModel):
    """One real model behind a route, with its list price in USD per million tokens."""

    provider: str
    model: str
    input_price: float = Field(ge=0)
    output_price: float = Field(ge=0)

    @property
    def id(self) -> str:
        return f"{self.provider}/{self.model}"

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000


class Config(BaseModel):
    providers: Dict[str, ProviderConfig]
    routes: Dict[str, List[Target]]
    requests_per_minute: int = Field(60, gt=0)
    cache_ttl_seconds: int = Field(3600, gt=0)
    failures_before_cooldown: int = Field(3, gt=0)
    cooldown_seconds: float = Field(30, gt=0)

    @model_validator(mode="after")
    def check_routes(self):
        for name, targets in self.routes.items():
            if not targets:
                raise ValueError(f"Route '{name}' has no targets")
            for target in targets:
                if target.provider not in self.providers:
                    raise ValueError(f"Route '{name}' uses unknown provider '{target.provider}'")
        return self


class Secrets(BaseModel):
    clients: Dict[str, str]  # gateway key -> client name
    redis_url: Optional[str] = None
    database: str = "usage.db"


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_secrets() -> Secrets:
    """GATEWAY_API_KEYS looks like "alice:key-one,bob:key-two"."""
    clients = {}
    for entry in filter(None, (e.strip() for e in os.getenv("GATEWAY_API_KEYS", "").split(","))):
        name, separator, key = entry.partition(":")
        if not (separator and name and key):
            raise ValueError("GATEWAY_API_KEYS must look like name:key,name:key")
        clients[key] = name
    if not clients:
        raise ValueError("Set GATEWAY_API_KEYS, otherwise nobody can use the gateway")
    return Secrets(
        clients=clients,
        redis_url=os.getenv("REDIS_URL") or None,
        database=os.getenv("USAGE_DB", "usage.db"),
    )
