"""Interactive CLI chat and OpenAI-compatible HTTP serving."""

from __future__ import annotations

import json
import time
import uuid

from wang_llm.inference.generator import GenerationConfig, TextGenerator


def run_cli_chat(
    generator: TextGenerator,
    gen_cfg: GenerationConfig,
    system_prompt: str = "You are a helpful AI assistant.",
    raw_completion: bool = False,
) -> None:
    """Interactive terminal chat loop with streaming output."""
    mode = "RAW COMPLETION" if raw_completion else "CHAT"
    print(f"=== wang-llm interactive {mode} (type '/reset' to clear, '/exit' to quit) ===")
    history: list[dict[str, str]] = (
        [{"role": "system", "content": system_prompt}] if system_prompt else []
    )

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            print("Bye!")
            break
        if user_input == "/reset":
            history = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("[Conversation reset]")
            continue

        print("Assistant> ", end="", flush=True)
        if raw_completion:
            for chunk in generator.stream_text(user_input, cfg=gen_cfg):
                print(chunk, end="", flush=True)
            print()
        else:
            history.append({"role": "user", "content": user_input})
            reply_parts: list[str] = []
            for chunk in generator.stream_chat(history, cfg=gen_cfg):
                print(chunk, end="", flush=True)
                reply_parts.append(chunk)
            print()
            history.append({"role": "assistant", "content": "".join(reply_parts)})


def create_openai_app(generator: TextGenerator, model_name: str = "wang-llm"):
    """Build a lightweight OpenAI-compatible FastAPI app (`/v1/chat/completions`)."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        from pydantic import BaseModel
    except ImportError as exc:
        raise ImportError(
            "FastAPI serving requires optional dependencies. Install with: `uv sync --extra serve`"
        ) from exc

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatCompletionRequest(BaseModel):
        model: str = model_name
        messages: list[ChatMessage]
        max_tokens: int = 256
        temperature: float = 0.7
        top_p: float = 0.9
        top_k: int = 50
        repetition_penalty: float = 1.1
        stream: bool = False

    app = FastAPI(title="wang-llm OpenAI-compatible Server")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "wang-llm"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        gen_cfg = GenerationConfig(
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
        )
        msgs = [m.model_dump() for m in req.messages]
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:

            def event_stream():
                for delta in generator.stream_chat(msgs, cfg=gen_cfg):
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                end_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        reply = generator.chat(msgs, cfg=gen_cfg)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
        }

    return app
