"""LLM client for any OpenAI-compatible endpoint (Groq, Gemini, OpenRouter, Ollama...)."""

from __future__ import annotations

import os
import time
from typing import Protocol

from legal_copilot.config import LLMSettings


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleClient:
    def __init__(self, settings: LLMSettings, max_retries: int = 3) -> None:
        from openai import OpenAI

        api_key = os.getenv(settings.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Set {settings.api_key_env} (see .env.example). "
                "Free keys: console.groq.com or aistudio.google.com"
            )
        self.settings = settings
        self.max_retries = max_retries
        self.client = OpenAI(
            base_url=settings.base_url, api_key=api_key, timeout=settings.timeout_s
        )
        # Token counts of the most recent call; read by the pipeline for cost tracking.
        self.last_usage: dict[str, int] = {}

    def complete(self, system: str, user: str) -> str:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                extra = None
                if self.settings.disable_thinking:
                    extra = {"thinking": {"type": "disabled"}}
                resp = self.client.chat.completions.create(
                    model=self.settings.model,
                    temperature=self.settings.temperature,
                    max_tokens=self.settings.max_tokens,
                    extra_body=extra,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                usage = getattr(resp, "usage", None)
                self.last_usage = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                }
                return resp.choices[0].message.content or ""
            except Exception as err:  # rate limits / transient network errors
                last_err = err
                time.sleep(2**attempt)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts") from last_err
