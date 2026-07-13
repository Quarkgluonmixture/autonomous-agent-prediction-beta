#!/usr/bin/env python3
"""OpenAI-compatible forwarding shim: competition catalog model names -> DeepSeek API.

The local evaluator's proxy mode sends chat completions with catalog-style
model names (e.g. "deepseek-ai/deepseek-v3.2", "google/gemini-3.5-flash").
The DeepSeek API only knows "deepseek-chat" / "deepseek-reasoner", so this
shim rewrites the model field, swaps in the real key, and forwards the
request (streaming or not) verbatim otherwise.

Usage:
    .venv/bin/python scripts/model_proxy_shim.py  # listens on 127.0.0.1:8642

Then in competition_data/.env:
    MODEL_PROXY_URL=http://127.0.0.1:8642/v1
    MODEL_PROXY_API_KEY=local-shim
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

REPO = Path(__file__).resolve().parent.parent
load_dotenv(REPO / "competition_data" / ".env")

DEEPSEEK_BASE = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
DEEPSEEK_KEY = os.environ["DEEPSEEK_API_KEY"]
DEFAULT_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
REASONER_MODEL = os.environ.get("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner")

app = FastAPI()
client = httpx.AsyncClient(timeout=600)


def map_model(requested: str) -> str:
    lowered = requested.lower()
    if "r1" in lowered or "reasoner" in lowered or "thinking" in lowered:
        return REASONER_MODEL
    return DEFAULT_MODEL


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    requested = body.get("model", "")
    body["model"] = map_model(requested)
    # DeepSeek rejects some passthrough params that mean nothing to it.
    for key in ("thinking", "thinking_config", "reasoning_effort", "extra_body"):
        body.pop(key, None)
    print(f"[shim] {requested} -> {body['model']} (stream={body.get('stream', False)})", flush=True)

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_KEY}",
        "Content-Type": "application/json",
    }
    url = f"{DEEPSEEK_BASE}/chat/completions"

    if body.get("stream"):
        upstream_request = client.build_request("POST", url, headers=headers, json=body)
        upstream = await client.send(upstream_request, stream=True)

        async def relay():
            # Rewrite the response model back to the requested catalog slug so
            # the evaluator's budget tracker can price the usage. SSE from
            # DeepSeek is line-delimited JSON, so patch per line.
            try:
                async for line in upstream.aiter_lines():
                    if line.startswith("data: {"):
                        try:
                            event = json.loads(line[6:])
                            event["model"] = requested
                            line = "data: " + json.dumps(event)
                        except json.JSONDecodeError:
                            pass
                    yield (line + "\n").encode()
            finally:
                await upstream.aclose()

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
        )

    upstream = await client.post(url, headers=headers, json=body)
    try:
        payload = upstream.json()
        if isinstance(payload, dict) and "model" in payload:
            payload["model"] = requested
    except json.JSONDecodeError:
        payload = {"error": {"message": upstream.text[:2000]}}
    if upstream.status_code != 200:
        print(f"[shim] upstream {upstream.status_code}: {str(payload)[:300]}", flush=True)
    return JSONResponse(payload, status_code=upstream.status_code)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": DEFAULT_MODEL, "object": "model"}]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8642, log_level="warning")
