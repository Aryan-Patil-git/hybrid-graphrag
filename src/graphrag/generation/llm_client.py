"""Optional OpenAI-compatible / llama.cpp LLM client (disabled by default).

Configure via environment variables:

* ``GRAPHRAG_LLM_BASE_URL``  e.g. ``http://127.0.0.1:8080/v1`` or ``http://localhost:11434/v1``
* ``GRAPHRAG_LLM_API_KEY``   optional bearer token
* ``GRAPHRAG_LLM_MODEL``     model name (default ``local-model``)
* ``GRAPHRAG_LLM_TIMEOUT``   seconds (default 30)

When the base URL is absent the client is disabled and the engine falls back
to the deterministic extractive composer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from ..models import Evidence

SYSTEM_PROMPT = (
    "You are a citation-strict technical assistant. Answer the question using ONLY the "
    "provided context blocks and graph paths. Rules:\n"
    "1. Every sentence must end with one or more citation tokens copied exactly from the context, "
    "in the form [source_id:Lstart-Lend] for prose/logs or [source_id:pN] for PDF pages.\n"
    "2. Never cite a source or line range that is not shown in the context.\n"
    "3. Output plain prose sentences only: no headings, no bullet markers, no preamble.\n"
    "4. If the context is insufficient, output nothing."
)


@dataclass
class LLMConfig:
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: str = "local-model"
    timeout: float = 30.0
    temperature: float = 0.0
    max_tokens: int = 700

    @classmethod
    def from_env(cls) -> "LLMConfig":
        env = os.environ
        base_url = (env.get("GRAPHRAG_LLM_BASE_URL") or "").strip() or None
        api_key = (env.get("GRAPHRAG_LLM_API_KEY") or "").strip() or None
        model = (env.get("GRAPHRAG_LLM_MODEL") or "local-model").strip()
        try:
            timeout = float(env.get("GRAPHRAG_LLM_TIMEOUT") or 30.0)
        except ValueError:
            timeout = 30.0
        return cls(base_url=base_url, api_key=api_key, model=model, timeout=timeout)

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def endpoint(self) -> str:
        base = (self.base_url or "").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"


def build_messages(query: str, evidence: list[Evidence], graph_paths: list[dict[str, Any]]) -> list[dict[str, str]]:
    blocks: list[str] = []
    for i, ev in enumerate(evidence, start=1):
        blocks.append(
            f"[{i}] citation={ev.citation()} source_id={ev.source_id} kind={ev.kind} "
            f"lines={ev.line_start}-{ev.line_end} title={ev.title!r}\n{ev.text}"
        )
    context = "\n\n".join(blocks) if blocks else "(no context)"
    if graph_paths:
        paths = "\n".join(f"- {p.get('text', '')}" for p in graph_paths[:6])
        context += f"\n\nGraph paths (derived from the context above):\n{paths}"
    user = f"{context}\n\nQuestion: {query}\n\nAnswer with citation-strict sentences only."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class LLMClient:
    """Minimal chat-completions client; returns ``None`` on any failure."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def complete(
        self,
        query: str,
        evidence: list[Evidence],
        graph_paths: list[dict[str, Any]],
    ) -> Optional[str]:
        if not self.enabled:
            return None
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": build_messages(query, evidence, graph_paths),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            response = httpx.post(
                self.config.endpoint(), json=payload, headers=headers, timeout=self.config.timeout
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            self.last_error = None
            return str(content).strip() or None
        except Exception as exc:  # network error, bad gateway, malformed payload...
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
