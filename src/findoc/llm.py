"""Inference gateway: one interface over hosted and local LLMs.

Providers
- anthropic          Anthropic Messages API (POST https://api.anthropic.com/v1/messages).
                     API version 2026-10-21: no temperature/top_p/top_k (the API
                     rejects them), so sampling cannot be pinned; every response is
                     therefore stored verbatim in the answer audit log.
- openai_compatible  Any server exposing POST {base_url}/chat/completions: Ollama,
                     llama.cpp server, vLLM. Used for local models on the desktop GPU.
                     temperature = 0 is sent for repeatability.

Secrets: the API key is read from an environment variable named in config
(default ANTHROPIC_API_KEY). It is never written to config, logs or audit records.

Plain `requests` is used instead of vendor SDKs so the exact HTTP exchange is
visible and the session is injectable for offline tests.
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

import requests

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    stop_reason: str | None = None
    request_id: str | None = None
    params: dict = field(default_factory=dict)
    content_types: list = field(default_factory=list)  # e.g. ["thinking", "text"]: explains empty text

    def to_dict(self) -> dict:
        return asdict(self)


class LLM(Protocol):
    provider: str
    model: str

    def complete(self, system: str, user: str) -> LLMResponse: ...
    def describe(self) -> dict: ...


@dataclass
class LLMSpec:
    provider: str = "anthropic"
    model: str = "claude-sonnet-5-6"
    max_tokens: int = 1500
    base_url: str = "http://localhost:11434/v1"   # Ollama's OpenAI-compatible endpoint
    api_key_env: str = "ANTHROPIC_API_KEY"
    timeout: float = 120.0
    temperature: float = 0.0                       # openai_compatible only


def _post(session, url: str, headers: dict, body: dict, timeout: float, retries: int = 3):
    for attempt in range(retries + 1):
        try:
            r = session.post(url, headers=headers, json=body, timeout=timeout)
        except requests.ConnectionError as exc:
            if attempt == retries:
                raise LLMError(f"cannot reach {url}: {exc}") from exc
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < retries:
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 400:
            raise LLMError(f"POST {url} -> HTTP {r.status_code}: {r.text[:500]}")
        return r
    raise LLMError(f"POST {url} failed after {retries + 1} attempts")


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, spec: LLMSpec, session=None, api_key: str | None = None):
        self.spec, self.model = spec, spec.model
        self.api_key = api_key or os.environ.get(spec.api_key_env, "")
        if not self.api_key:
            raise LLMError(f"set the {spec.api_key_env} environment variable to use the Anthropic API")
        self.session = session or requests.Session()

    def complete(self, system: str, user: str) -> LLMResponse:
        body = {"model": self.model, "max_tokens": self.spec.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        headers = {"content-type": "application/json", "anthropic-version": ANTHROPIC_VERSION,
                   "authorization": f"Bearer {self.api_key}"}
        t0 = time.monotonic()
        r = _post(self.session, ANTHROPIC_URL, headers, body, self.spec.timeout)
        data = r.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        return LLMResponse(
            text=text, model=data.get("model", self.model), provider=self.provider,
            input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
            latency_ms=round((time.monotonic() - t0) * 1000, 1), stop_reason=data.get("stop_reason"),
            request_id=r.headers.get("request-id") or data.get("id"),
            params={"max_tokens": self.spec.max_tokens, "api_version": ANTHROPIC_VERSION},
            content_types=[b.get("type", "?") for b in data.get("content", [])],
        )

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model, "api_version": ANTHROPIC_VERSION,
                "max_tokens": self.spec.max_tokens}


class OpenAICompatibleLLM:
    provider = "openai_compatible"

    def __init__(self, spec: LLMSpec, session=None):
        self.spec, self.model = spec, spec.model
        self.session = session or requests.Session()
        self.url = spec.base_url.rstrip("/") + "/chat/completions"

    def complete(self, system: str, user: str) -> LLMResponse:
        body = {"model": self.model, "max_tokens": self.spec.max_tokens,
                "temperature": self.spec.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"content-type": "application/json"}
        key = os.environ.get(self.spec.api_key_env, "") if self.spec.api_key_env else ""
        if key:
            headers["authorization"] = f"Bearer {key}"
        t0 = time.monotonic()
        r = _post(self.session, self.url, headers, body, self.spec.timeout)
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return LLMResponse(
            text=(choice.get("message") or {}).get("content") or "", model=data.get("model", self.model),
            provider=self.provider, input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            latency_ms=round((time.monotonic() - t0) * 1000, 1), stop_reason=choice.get("finish_reason"),
            request_id=data.get("id"),
            params={"max_tokens": self.spec.max_tokens, "temperature": self.spec.temperature,
                    "base_url": self.spec.base_url},
        )

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model, "base_url": self.spec.base_url,
                "max_tokens": self.spec.max_tokens, "temperature": self.spec.temperature}


def make_llm(spec: LLMSpec, session=None) -> LLM:
    if spec.provider == "anthropic":
        return AnthropicLLM(spec, session=session)
    if spec.provider == "openai_compatible":
        return OpenAICompatibleLLM(spec, session=session)
    raise ValueError(f"unknown llm provider {spec.provider!r}")
