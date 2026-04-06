from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from app.config import Settings
from app.schemas import ChatMessage


class LocalLLMError(RuntimeError):
    pass


class LocalLLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def chat(
        self,
        *,
        messages: list[ChatMessage],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if self.settings.llm_provider == "ollama":
            return await self._chat_ollama(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        if self.settings.llm_provider in {"openai_compatible", "openai"}:
            return await self._chat_openai_compatible(
                messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p
            )
        raise LocalLLMError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    def stream_chat(
        self,
        *,
        messages: list[ChatMessage],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> AsyncIterator[str]:
        if self.settings.llm_provider == "ollama":
            return self._stream_ollama(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        if self.settings.llm_provider in {"openai_compatible", "openai"}:
            return self._stream_openai_compatible(
                messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p
            )
        raise LocalLLMError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    async def _chat_ollama(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        top_p: float | None,
    ) -> tuple[str, dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [message.model_dump() for message in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if top_p is not None:
            payload["options"]["top_p"] = top_p

        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            response = await client.post(f"{self.settings.llm_base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        reply = data.get("message", {}).get("content", "")
        if not reply:
            raise LocalLLMError("Ollama returned an empty reply")
        return reply, data

    async def _chat_openai_compatible(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        top_p: float | None,
    ) -> tuple[str, dict[str, Any]]:
        headers = {}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p

        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds, headers=headers) as client:
            response = await client.post(f"{self.settings.llm_base_url}/v1/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise LocalLLMError("OpenAI-compatible server returned no choices")
        reply = choices[0].get("message", {}).get("content", "")
        if not reply:
            raise LocalLLMError("OpenAI-compatible server returned an empty reply")
        return reply, data

    def _stream_ollama(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        top_p: float | None,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [message.model_dump() for message in messages],
            "stream": True,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if top_p is not None:
            payload["options"]["top_p"] = top_p

        async def generator() -> AsyncIterator[str]:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                async with client.stream("POST", f"{self.settings.llm_base_url}/api/chat", json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk

        return generator()

    def _stream_openai_compatible(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        top_p: float | None,
    ) -> AsyncIterator[str]:
        headers = {}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p

        async def generator() -> AsyncIterator[str]:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds, headers=headers) as client:
                async with client.stream("POST", f"{self.settings.llm_base_url}/v1/chat/completions", json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line.removeprefix("data:").strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content

        return generator()
