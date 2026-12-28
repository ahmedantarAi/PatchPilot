"""OpenRouter API provider for open-weights & frontier models (e.g. Gemma 4).

Adheres to SPEC §9 & DECISIONS.md D-04, D-14, D-42.
Never send non-public code (SPEC §9).
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from patchpilot.config import Settings
from patchpilot.providers.base import (
    LLMRequest,
    LLMResponse,
    PrivacyViolationError,
    ProviderError,
    SleepFn,
    Usage,
    _extract_secrets_for_redaction,
    _redact_secrets,
    _sanitize_token_count,
    post_json_with_retry,
)

OPENROUTER_API_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterProvider:
    name = "openrouter"

    def __init__(
        self,
        api_key: str,
        default_model: str,
        timeout_s: float | None = None,
        *,
        base_url: str = OPENROUTER_API_BASE_URL,
        max_attempts: int | None = None,
        retry_base_delay_s: float | None = None,
        retry_max_delay_s: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._api_key = api_key
        self.default_model = default_model
        self.base_url = base_url.rstrip("/")
        if (
            timeout_s is None
            or max_attempts is None
            or retry_base_delay_s is None
            or retry_max_delay_s is None
        ):
            cfg = Settings()
            self.timeout_s = timeout_s if timeout_s is not None else cfg.request_timeout_s
            self.max_attempts = max_attempts if max_attempts is not None else cfg.max_attempts
            self.retry_base_delay_s = (
                retry_base_delay_s if retry_base_delay_s is not None else cfg.retry_base_delay_s
            )
            self.retry_max_delay_s = (
                retry_max_delay_s if retry_max_delay_s is not None else cfg.retry_max_delay_s
            )
        else:
            self.timeout_s = timeout_s
            self.max_attempts = max_attempts
            self.retry_base_delay_s = retry_base_delay_s
            self.retry_max_delay_s = retry_max_delay_s
        self._transport = transport
        self._sleep = sleep

    def __repr__(self) -> str:
        secrets = _extract_secrets_for_redaction(
            self.base_url,
            {"Authorization": f"Bearer {self._api_key}"},
        )
        safe_model = _redact_secrets(self.default_model, secrets)
        return (
            f"OpenRouterProvider(default_model={safe_model!r}, "
            "api_key='***', credentials='***REDACTED***')"
        )

    def __str__(self) -> str:
        return self.__repr__()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if request.data_class != "public":
            raise PrivacyViolationError(
                f"openrouter: refusing request with data_class={request.data_class!r}; "
                "only 'public' is allowed (SPEC §9)"
            )

        model = (request.model or self.default_model).strip()
        if not model:
            raise ProviderError("openrouter: model name is empty; set PP_OPENROUTER_MODEL in .env")

        api_key = self._api_key.strip()
        if not api_key:
            raise ProviderError("openrouter: API key is empty; set PP_OPENROUTER_API_KEY in .env")

        if not request.messages:
            raise ProviderError("openrouter: request.messages must not be empty")

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "PatchPilot",
            "Content-Type": "application/json",
        }

        data = await post_json_with_retry(
            provider_name=self.name,
            url=url,
            payload=payload,
            headers=headers,
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            retry_base_delay_s=self.retry_base_delay_s,
            retry_max_delay_s=self.retry_max_delay_s,
            transport=self._transport,
            sleep=self._sleep,
        )

        if "error" in data and data["error"]:
            err_obj = data["error"]
            err_msg = (
                err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            )
            secrets = _extract_secrets_for_redaction(url, headers)
            safe_err = _redact_secrets(str(err_msg), secrets)
            raise ProviderError(f"openrouter: error in response payload: {safe_err}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("openrouter: malformed response (missing or empty 'choices')")

        choice0 = choices[0]
        if not isinstance(choice0, dict):
            raise ProviderError("openrouter: malformed response ('choices[0]' is not an object)")

        if "error" in choice0 and choice0["error"]:
            err_obj = choice0["error"]
            err_msg = (
                err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            )
            secrets = _extract_secrets_for_redaction(url, headers)
            safe_err = _redact_secrets(str(err_msg), secrets)
            raise ProviderError(f"openrouter: choice error: {safe_err}")

        finish_reason = choice0.get("finish_reason")
        native_finish_reason = choice0.get("native_finish_reason")
        for reason_val in (finish_reason, native_finish_reason):
            if isinstance(reason_val, str) and reason_val.strip():
                reason_lower = reason_val.strip().lower()
                if reason_lower in ("length", "max_tokens"):
                    raise ProviderError(
                        "openrouter: response truncated (finish_reason='length'); "
                        "increase max_tokens"
                    )
                if reason_lower in (
                    "content_filter",
                    "safety",
                    "recitation",
                    "blocklist",
                    "prohibited_content",
                    "spii",
                    "error",
                ):
                    raise ProviderError(
                        "openrouter: response blocked by safety/content filter "
                        f"(finish_reason={reason_val!r})"
                    )

        message_obj = choice0.get("message")
        if not isinstance(message_obj, dict):
            raise ProviderError("openrouter: malformed response (missing 'choices[0].message')")

        content = message_obj.get("content")
        if not isinstance(content, str):
            raise ProviderError(
                "openrouter: malformed response (missing string content in message)"
            )
        if not content.strip():
            raise ProviderError(
                "openrouter: empty response content in 'choices[0].message.content'"
            )

        raw_usage = data.get("usage")
        prompt_tokens = 0
        completion_tokens = 0
        if isinstance(raw_usage, dict):
            prompt_tokens = _sanitize_token_count(raw_usage.get("prompt_tokens", 0))
            completion_tokens = _sanitize_token_count(raw_usage.get("completion_tokens", 0))

        resp_model = data.get("model")
        effective_model = resp_model if isinstance(resp_model, str) and resp_model else model

        return LLMResponse(
            text=content,
            model=effective_model,
            provider=self.name,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )
