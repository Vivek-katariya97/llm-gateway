from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = None


class ChatRequest(BaseModel):
    """The OpenAI chat format. Fields not listed here are passed on to the provider."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[Message] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = Field(None, ge=0, le=2)

    def upstream_payload(self) -> dict:
        return self.model_dump(exclude_unset=True, exclude={"model", "stream", "stream_options"})
