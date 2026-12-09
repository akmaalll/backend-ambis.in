"""Thin async client for any OpenAI-compatible LLM endpoint.

Currently pointed at Google Gemini's OpenAI-compatible endpoint
(https://generativelanguage.googleapis.com/v1beta/openai) via LLM_BASE_URL /
LLM_API_KEY; 9router was dropped as of 2026-10-04 (see the vault Decision
"Lepas 9router" under Projects/ambis-in). This deliberately talks OpenAI
chat-completions shape over plain httpx (already a dependency), so no SDK is
needed and the provider can be swapped by configuration alone.

Single-shot, constrained-JSON calls only — no streaming, no tool-calling.
Transient failures (timeouts, connection errors, 5xx) get a small manual
retry with backoff (no new dependency, e.g. `tenacity` — plain `asyncio.sleep`
is enough for this call volume); 4xx responses are not retried since retrying
a bad request/auth failure can't succeed.

Also exposes `embed()` for the same endpoint's `/embeddings` route (model
`gemini-embedding-001`, 768 dims) — reuses the same connection pool and
retry/backoff logic. Note: not every OpenAI-compatible provider has
`/embeddings` (e.g. Groq does not), so chat and embeddings share one base URL.
"""
import asyncio
import json
import logging
import math
import re

import httpx

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3
_BASE_BACKOFF_SECONDS = 0.5
# A rate-limit (429) wait longer than this is not worth holding the caller for.
_MAX_RATE_LIMIT_WAIT_SECONDS = 15.0


def _rate_limit_delay(response: httpx.Response) -> float | None:
    """Seconds to wait before retrying a 429, or None when waiting will not help:
    a daily quota ("PerDay"), or a suggested wait above the cap."""
    text = response.text or ""
    if "PerDay" in text:
        return None
    delay: float | None = None
    header = response.headers.get("retry-after")
    if header:
        try:
            delay = float(header)
        except ValueError:
            delay = None
    if delay is None:
        match = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', text)
        if match:
            delay = float(match.group(1))
    if delay is None:
        delay = 5.0
    return delay if delay <= _MAX_RATE_LIMIT_WAIT_SECONDS else None


class LLMResponseError(Exception):
    """Raised when the LLM endpoint returns an HTTP error, a non-JSON body, or JSON
    that doesn't parse as an object. Callers (Evaluator/Diagnostician) decide
    what to do next — this class only reports that the contract was broken.

    `status_code` is the HTTP status when the failure was an HTTP error response
    (None for transport errors and malformed bodies), so callers can tell a
    quota 429 from a bad request."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _normalize(vector: list[float]) -> list[float]:
    """L2-normalize a vector to unit length.

    gemini-embedding-001 returns a unit vector at its native 3072 dims, but
    the `dimensions`-truncated output (Matryoshka truncation) was NOT
    re-normalized server-side when measured through the former 9router proxy
    (norm ~0.567 at 768 dims); re-normalizing here keeps vectors consistent
    whatever the provider does. Cosine
    similarity — what curriculum_chunks' HNSW index uses — is scale-invariant,
    so this isn't required for correctness, but it keeps stored vectors
    consistent in case anything ever needs inner-product/L2 distance instead.
    """
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return vector
    return [x / norm for x in vector]


class LLMClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        # One shared connection pool for the lifetime of this client, instead
        # of a fresh TCP+TLS handshake per call — call aclose() when done
        # (app shutdown, or end of a one-off script like eval/run_eval.py).
        self._client = httpx.AsyncClient(timeout=timeout)
        self.usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post_with_retry(self, path: str, payload: dict, retry_rate_limit: bool = False) -> dict:
        """POST {base_url}{path} with the shared retry/backoff policy, return
        the parsed JSON response body. Shared by complete_json and embed."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}{path}"

        response: httpx.Response | None = None
        for attempt in range(_MAX_ATTEMPTS):
            is_last_attempt = attempt == _MAX_ATTEMPTS - 1
            try:
                response = await self._client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and retry_rate_limit and not is_last_attempt:
                    wait = _rate_limit_delay(exc.response)
                    if wait is not None:
                        await asyncio.sleep(wait)
                        continue
                if exc.response.status_code < 500 or is_last_attempt:
                    raise LLMResponseError(
                        f"LLM request to {path} failed: {exc}", status_code=exc.response.status_code
                    ) from exc
            except httpx.HTTPError as exc:
                if is_last_attempt:
                    raise LLMResponseError(f"LLM request to {path} failed: {exc}") from exc
            await asyncio.sleep(_BASE_BACKOFF_SECONDS * (2**attempt))

        assert response is not None  # loop always raises or breaks with a response
        content_type = response.headers.get("content-type", "")
        text = response.text
        if "text/event-stream" in content_type or text.lstrip().startswith("data:"):
            # Handle unexpected SSE stream gracefully by aggregating chunks
            aggregated_content = []
            for line in text.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        if "content" in delta and delta["content"]:
                            aggregated_content.append(delta["content"])
                        msg = choices[0].get("message", {})
                        if "content" in msg and msg["content"]:
                            aggregated_content.append(msg["content"])
                except json.JSONDecodeError:
                    continue
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "".join(aggregated_content),
                        }
                    }
                ]
            }

        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"LLM endpoint returned invalid JSON: {exc}") from exc

    def _record_usage(self, model: str, body: dict) -> None:
        """Accumulate token usage reported by the provider (absent fields count as 0).

        Cached prompt tokens: OpenAI shape `prompt_tokens_details.cached_tokens`,
        DeepSeek shape `prompt_cache_hit_tokens`.
        """
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict):
            usage = {}
        details = usage.get("prompt_tokens_details") or {}
        cached = usage.get("prompt_cache_hit_tokens") or (details.get("cached_tokens") if isinstance(details, dict) else 0) or 0
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        totals = self.usage_totals
        totals["calls"] += 1
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += completion
        totals["cached_tokens"] += cached
        logger.debug("llm usage model=%s prompt=%s completion=%s cached=%s", model, prompt, completion, cached)

    async def complete_json(self, model: str, system_prompt: str, user_prompt: str) -> dict:
        """POST {base_url}/chat/completions with response_format=json_object,
        return the parsed JSON body of choices[0].message.content.

        response_format only guarantees the reply IS JSON, not its shape —
        callers must still validate the keys/values they expect.
        """
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        body = await self._post_with_retry("/chat/completions", payload, retry_rate_limit=True)
        self._record_usage(model, body)

        content = ""
        try:
            content = body["choices"][0]["message"]["content"]
            cleaned = content.strip()
            # Strip markdown fences e.g. ```json ... ``` or ``` ... ```
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned, strict=False)
        except (KeyError, IndexError, TypeError):
            raise LLMResponseError(f"LLM response was not the expected format: {body!r}")
        except json.JSONDecodeError as exc:
            # Fallback: try to extract JSON object substring {...}
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0), strict=False)
                except json.JSONDecodeError:
                    raise LLMResponseError(f"LLM response was not valid JSON: {exc}") from exc
            else:
                raise LLMResponseError(f"LLM response was not valid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LLMResponseError(f"LLM JSON content was not an object: {parsed!r}")

        return parsed

    async def embed(
        self,
        texts: list[str],
        model: str,
        dimensions: int | None = None,
        extra: dict | None = None,
    ) -> list[list[float]]:
        """POST {base_url}/embeddings, return one unit-normalized vector per
        input text, in the same order as `texts` (re-sorted by the response's
        own `index` field — the OpenAI shape does not guarantee row order).

        `dimensions` requests Matryoshka truncation (e.g. 768 to match
        curriculum_chunks.embedding's vector(768) column) — omit for the
        model's native dimensionality. `extra` merges additional fields into the
        request body (the local embedding service reads `task`: query|document).
        """
        if not texts:
            return []

        payload: dict = {"model": model, "input": texts}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if extra:
            payload.update(extra)
        body = await self._post_with_retry("/embeddings", payload)

        try:
            # `index` is optional: Gemini's OpenAI-compatible endpoint omits it and returns rows in input order.
            rows = [
                row
                for _, row in sorted(
                    enumerate(body["data"]),
                    key=lambda pair: pair[1].get("index", pair[0]),
                )
            ]
            vectors = [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise LLMResponseError(f"LLM embeddings response was not the expected shape: {exc}") from exc

        if len(vectors) != len(texts):
            raise LLMResponseError(
                f"LLM endpoint returned {len(vectors)} embedding(s) for {len(texts)} input(s)"
            )

        return [_normalize(vector) for vector in vectors]
