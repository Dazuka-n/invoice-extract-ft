"""LLM adapters. Everything that talks to a model goes through ``LLMClient``.

Two implementations: Anthropic (generation, judge, prompted baselines) and an
OpenAI-compatible client for the vLLM endpoint that serves the fine-tuned model (ADR-004).
"""

import time
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import openai
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from invoice_extract.core.exceptions import UpstreamLLMError

Message = dict[str, str]


@dataclass(frozen=True)
class Completion:
    """One model response plus what the eval needs to price and time it."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

    def __add__(self, other: "Completion") -> "Completion":
        """Fold a retry into the first call so the eval sees total cost and wall time."""
        return Completion(
            text=other.text,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            latency_ms=self.latency_ms + other.latency_ms,
        )


class LLMClient(Protocol):
    """Chat completion port. Services depend on this, never on a vendor SDK."""

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        """Return the model's reply to ``messages``."""
        ...


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return isinstance(exc, anthropic.APIConnectionError)


class AnthropicClient:
    """Claude via ``AsyncAnthropic``. Retries 429/5xx with jittered backoff, then raises once."""

    def __init__(self, api_key: str, *, max_attempts: int = 6) -> None:
        # SDK retries are off so tenacity is the single retry layer (easier to reason about
        # when a 3k-example generation run hits rate limits).
        self._client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)
        self._max_attempts = max_attempts

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        """See ``LLMClient.complete``.

        ``temperature`` is accepted for protocol compatibility but not sent: current Claude
        models and the current API version reject sampling parameters. Output diversity for
        the generator comes from the randomised spec in the user message instead.
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": turns}
        if system:
            kwargs["system"] = system
        if json_schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}

        call = retry(
            retry=retry_if_exception(_is_retryable),
            wait=wait_random_exponential(multiplier=1, max=30),
            stop=stop_after_attempt(self._max_attempts),
            reraise=True,
        )(self._client.messages.create)

        started = time.perf_counter()
        try:
            resp = await call(**kwargs)
        except anthropic.APIStatusError as e:
            raise UpstreamLLMError("anthropic", e.status_code, e.message) from e
        except anthropic.APIConnectionError as e:
            raise UpstreamLLMError("anthropic", 0, str(e)) from e
        latency_ms = (time.perf_counter() - started) * 1000

        text = "".join(block.text for block in resp.content if block.type == "text")
        return Completion(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
        )


class OpenAICompatibleClient:
    """vLLM's OpenAI-compatible server. ``json_schema`` becomes vLLM guided decoding (ADR-004)."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY") -> None:
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        """See ``LLMClient.complete``."""
        extra_body = {"guided_json": json_schema} if json_schema is not None else None
        started = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body=extra_body,
            )
        except openai.APIStatusError as e:
            raise UpstreamLLMError("vllm", e.status_code, e.message) from e
        except openai.APIConnectionError as e:
            raise UpstreamLLMError("vllm", 0, str(e)) from e
        latency_ms = (time.perf_counter() - started) * 1000

        usage = resp.usage
        return Completion(
            text=resp.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )
