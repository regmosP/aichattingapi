from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import settings
from app.llm_clients import LocalLLMClient, LocalLLMError
from app.schemas import ChatMessage, ChatRequest, ChatResponse, HealthResponse

app = FastAPI(
    title="Game Local AI Chat API",
    version="1.0.0",
    description="Bridge API between a game and a local LLM",
)

if settings.cors_origins == "*":
    allow_origins = ["*"]
else:
    allow_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=settings.cors_origins != "*",
    allow_methods=["*"],
    allow_headers=["*"],
)


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def get_llm_client() -> LocalLLMClient:
    return LocalLLMClient(settings)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", provider=settings.llm_provider, model=settings.llm_model)


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": settings.llm_model,
                "object": "model",
                "provider": settings.llm_provider,
                "base_url": settings.llm_base_url,
            }
        ],
    }


@app.post("/api/chat", dependencies=[Depends(verify_api_key)])
async def chat(request: ChatRequest, client: LocalLLMClient = Depends(get_llm_client)) -> ChatResponse | StreamingResponse:
    conversation: list[ChatMessage] = []
    if request.system_prompt:
        conversation.append(ChatMessage(role="system", content=request.system_prompt))
    conversation.extend(request.history)
    conversation.append(ChatMessage(role="user", content=request.message))

    if request.stream:
        async def event_stream() -> Any:
            reply_parts: list[str] = []
            try:
                stream = client.stream_chat(
                    messages=conversation,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    top_p=request.top_p,
                )
                async for chunk in stream:
                    reply_parts.append(chunk)
                    yield f"event: chunk\ndata: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
                yield f"event: done\ndata: {json.dumps({'reply': ''.join(reply_parts)}, ensure_ascii=False)}\n\n"
            except LocalLLMError as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
            except Exception:
                yield f"event: error\ndata: {json.dumps({'detail': 'Failed to reach local LLM'}, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        reply, raw = await client.chat(messages=conversation, temperature=request.temperature, max_tokens=request.max_tokens, top_p=request.top_p)
    except LocalLLMError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive wrapper for upstream transport issues
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Failed to reach local LLM") from exc

    return ChatResponse(
        request_id=str(uuid.uuid4()),
        session_id=request.session_id,
        player_id=request.player_id,
        npc_id=request.npc_id,
        provider=settings.llm_provider,
        model=settings.llm_model,
        reply=reply,
        raw=raw,
    )
