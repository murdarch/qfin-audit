"""Zero-dependency OpenAI-compatible `vLLM` client with exact per-call token, latency, and transcript metering."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LLMCallReceipt:
    role_name: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    prompt_preview: str
    response_text: str


@dataclass
class DecisionTelemetry:
    framework: str
    real_ticker: str
    real_date: str
    display_ticker: str
    display_date: str
    masked: bool
    seed: int
    action: str  # "BUY" | "HOLD" | "SELL"
    target_weight: float  # e.g. +1.0, 0.0, -1.0 (or long-only 1.0 / 0.0)
    raw_rating: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    wall_time_s: float = 0.0
    leak_violations: list[str] = field(default_factory=list)
    calls: list[LLMCallReceipt] = field(default_factory=list)

    def full_transcript(self) -> str:
        parts = []
        for c in self.calls:
            parts.append(f"[{c.role_name} PROMPT]\n{c.prompt_preview}\n[{c.role_name} RESPONSE]\n{c.response_text}")
        return "\n\n".join(parts)

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        # Keep calls concise in JSONL summary receipts
        for c in d["calls"]:
            c["prompt_preview"] = c["prompt_preview"][:240]
            c["response_text"] = c["response_text"][:500]
        return d


class MeteredVLLMClient:
    """Thread-safe OpenAI-compatible chat completions client for local `vLLM` endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen3.8-Flash-Next",
        enable_thinking: bool = False,
        timeout_s: float = 90.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enable_thinking = enable_thinking
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, Any]],
        role_name: str,
        temperature: float = 0.2,
        seed: int = 42,
        max_tokens: int = 700,
    ) -> LLMCallReceipt:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "seed": int(seed),
            "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": bool(self.enable_thinking)},
        }
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")

        # Build plain-text preview of prompt messages (stripping base64 image payloads so leak-checks inspect text!)
        preview_chunks = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                preview_chunks.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        preview_chunks.append(str(item.get("text", "")))
        prompt_text_for_audit = "\n".join(preview_chunks)

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                choice = res["choices"][0]["message"]
                text = choice.get("content")
                if text is None:
                    text = choice.get("reasoning_content") or ""
                usage = res.get("usage") or {}
                comp_details = usage.get("completion_tokens_details") or {}
                return LLMCallReceipt(
                    role_name=role_name,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    reasoning_tokens=int(comp_details.get("reasoning_tokens", 0)),
                    latency_s=round(dt, 4),
                    prompt_preview=prompt_text_for_audit,
                    response_text=str(text).strip(),
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM chat failed after {self.max_retries} attempts ({role_name}): {last_err}")
