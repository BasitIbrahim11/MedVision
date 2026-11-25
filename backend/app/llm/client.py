"""Minimal Ollama chat client.

The default model is ``qwen3-vl:8b-instruct``. Thinking builds (e.g. ``qwen3-vl:8b``) always
emit a long reasoning trace before the answer and ignore ``think: false`` (measured: ~6k
reasoning tokens / ~2 min for one grounded answer), so for them ``num_predict`` is enlarged
by a reasoning budget.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import httpx

from app.core.config import get_settings
from app.services import telemetry

log = logging.getLogger("medvision.llm")
THINK_BUDGET = 8192
KEEP_ALIVE = "60m"  # the GPU manager still asks Ollama to unload when an imaging model needs the memory
_THINK_TAG = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    runtime_ms: float
    eval_tokens: int
    truncated: bool
    prompt_tokens: int = 0


@lru_cache(maxsize=4)
def is_thinking_model(model: str) -> bool:
    try:
        r = httpx.post(f"{get_settings().ollama_url}/api/show", json={"model": model}, timeout=10)
        return "thinking" in r.json().get("capabilities", [])
    except (httpx.HTTPError, ValueError):
        return False


def warm() -> None:
    """Load the model into memory ahead of the first question (an empty generate request loads it)."""
    s = get_settings()
    try:
        httpx.post(
            f"{s.ollama_url}/api/generate", json={"model": s.llm_model, "keep_alive": KEEP_ALIVE}, timeout=120
        )
    except httpx.HTTPError:
        log.warning("LLM warm-up failed", exc_info=True)


def chat(
    messages: list[dict],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    images: list[bytes] | None = None,
    on_text: Callable[[str], None] | None = None,
) -> LLMResult:
    """messages: [{"role": "system"|"user"|"assistant", "content": str}]; images attach to the last user turn.
    ``on_text`` receives the accumulated answer while it streams (for progressive display)."""
    s = get_settings()
    msgs = [dict(m) for m in messages]
    if images:
        msgs[-1]["images"] = [base64.b64encode(i).decode() for i in images]
    body = {
        "model": s.llm_model,
        "messages": msgs,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_ctx": s.llm_num_ctx,
            "num_predict": max_tokens + (THINK_BUDGET if is_thinking_model(s.llm_model) else 0),
            "top_p": 0.9,
            "repeat_penalty": 1.05,
        },
    }
    t0 = time.perf_counter()
    parts: list[str] = []
    final: dict = {}
    try:
        with httpx.stream("POST", f"{s.ollama_url}/api/chat", json=body, timeout=s.llm_timeout_s) as r:
            if r.status_code != 200:
                r.read()
                raise LLMError(f"Language model error {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise LLMError(f"Language model error: {chunk['error']}")
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    parts.append(piece)
                    if on_text:
                        on_text(_THINK_TAG.sub("", "".join(parts)))
                if chunk.get("done"):
                    final = chunk
    except httpx.HTTPError as exc:
        raise LLMError(
            f"Language model service unreachable at {s.ollama_url}: {exc.__class__.__name__}"
        ) from exc
    text = _THINK_TAG.sub("", "".join(parts)).strip()
    if not text:
        raise LLMError("The language model produced no answer (reasoning budget exhausted).")
    runtime_ms = round((time.perf_counter() - t0) * 1000, 1)
    telemetry.record_latency("llm", runtime_ms, int(final.get("eval_count", 0)))
    return LLMResult(
        text=text,
        model=s.llm_model,
        runtime_ms=runtime_ms,
        eval_tokens=int(final.get("eval_count", 0)),
        truncated=final.get("done_reason") == "length",
        prompt_tokens=int(final.get("prompt_eval_count", 0)),
    )
