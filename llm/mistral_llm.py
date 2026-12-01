"""
Mistral La Plateforme client (OpenAI-compatible chat completions).
Stdlib urllib only, same public interface as GroqLLM / OllamaLLM.
"""

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from llm.prompt import build_messages
from config.settings import settings

logger = logging.getLogger(__name__)


class MistralLLM:
    def __init__(self):
        if not settings.MISTRAL_API_KEY:
            raise ValueError(
                "MISTRAL_API_KEY is not set. Add it to .env or as a secret in your HF Space."
            )
        self.api_key = settings.MISTRAL_API_KEY
        self.model = settings.MISTRAL_MODEL
        self.url = settings.MISTRAL_API_URL
        self.max_tokens = settings.MISTRAL_MAX_TOKENS
        self.temperature = settings.MISTRAL_TEMPERATURE
        logger.info(f"MistralLLM ready — model: {self.model}")

    def answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        model = model_override or self.model
        if not chunks:
            return self._not_in_context(model, chunks)

        payload = {
            "model": model,
            "messages": build_messages(query, chunks),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        logger.info(f"Sending query to Mistral [{model}] — {len(chunks)} chunks")

        try:
            raw_answer = self._post(payload).strip()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            logger.error(f"Mistral HTTP {exc.code}: {body}")
            if exc.code == 401:
                raise ConnectionError("Mistral API key is invalid or expired.") from exc
            if exc.code == 429:
                raise ConnectionError("Mistral rate limit exceeded. Retry shortly.") from exc
            raise ConnectionError(f"Mistral API error {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            logger.error(f"Mistral connection failed: {exc}")
            raise ConnectionError(f"Cannot reach Mistral API: {exc}") from exc

        for prefix in ("Answer:", "ANSWER:", "answer:"):
            if raw_answer.startswith(prefix):
                raw_answer = raw_answer[len(prefix):].strip()
                break

        grounded = raw_answer != "NOT_IN_CONTEXT"
        return {
            "answer":      raw_answer,
            "sources":     self._extract_sources(chunks) if grounded else [],
            "model":       model,
            "chunks_used": len(chunks),
            "grounded":    grounded,
        }

    def health_check(self) -> bool:
        """GET /v1/models — validates key + connectivity without spending tokens."""
        try:
            base = self.url.rsplit("/chat/completions", 1)[0]
            req = urllib.request.Request(
                f"{base}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except Exception as exc:
            logger.error(f"Mistral health check failed: {exc}")
            return False

    def _post(self, payload: Dict[str, Any]) -> str:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[str]:
        if not chunks:
            return []
        top = chunks[0].get("rerank_score", 0.0)
        seen, sources = set(), []
        for c in chunks:
            if top - c.get("rerank_score", 0.0) <= 2.0:
                src = c.get("metadata", {}).get("source_file", "unknown")
                if src not in seen:
                    seen.add(src)
                    sources.append(src)
        return sources

    def _not_in_context(self, model: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"answer": "NOT_IN_CONTEXT", "sources": [], "model": model,
                "chunks_used": len(chunks), "grounded": False}
