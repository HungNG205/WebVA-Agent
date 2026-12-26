"""Ollama HTTP client with transient tunnel retry, separate token budgets, and telemetry."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import OllamaConfig

TModel = TypeVar("TModel", bound=BaseModel)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504, 524})


def strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def extract_think_and_content(msg: dict[str, Any]) -> tuple[str, str]:
    """Separate Qwen3/Ollama thinking trace (`message.thinking` + `<think>` blocks) from final content."""
    raw_content = str(msg.get("content") or "")
    native_thinking = str(msg.get("thinking") or "")
    inline_thinks = [m.group(0) for m in _THINK_BLOCK_RE.finditer(raw_content)]
    thinking_parts = [p.strip() for p in [native_thinking, *inline_thinks] if p and p.strip()]
    thinking_text = "\n".join(thinking_parts)
    clean_content = strip_think_tags(raw_content)
    return thinking_text, clean_content


def measure_repetition_ratio(text: str) -> tuple[float, bool]:
    """Compute deterministic sliding-window repetition ratio without heuristics tied to any dataset."""
    s = (text or "").strip()
    if len(s) < 160:
        return 0.0, False
    words = s.split()
    if len(words) >= 24:
        n = 6
        windows = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    else:
        step = 8
        win = 32
        if len(s) <= win:
            return 0.0, False
        windows = [s[i : i + win] for i in range(0, len(s) - win + 1, step)]
    if not windows:
        return 0.0, False
    ratio = round(max(0.0, 1.0 - (len(set(windows)) / len(windows))), 4)
    suspected = bool(len(s) >= 400 and ratio >= 0.45)
    return ratio, suspected


@dataclass
class ChatResult:
    content: str
    latency_ms: float
    model: str
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ms: float = 0.0
    model_duration_ms: float = 0.0
    eval_duration_ms: float = 0.0
    done_reason: str = ""
    thinking_chars: int = 0
    repeat_ratio: float = 0.0
    repetition_suspected: bool = False


@dataclass
class StructuredResult:
    parsed: Any | None
    raw_content: str
    retries_used: int = 0
    latency_ms: float = 0.0
    model: str = ""
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ms: float = 0.0
    error: str | None = None
    error_type: str | None = None
    attempt_logs: list[dict[str, Any]] = field(default_factory=list)


def _classify_structured_error(exc: Exception) -> str:
    """Classify structured LLM failure into a deterministic, auditable error category."""
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)):
        return "connection_error"
    if isinstance(exc, httpx.HTTPError):
        return "http_error"
    if isinstance(exc, json.JSONDecodeError):
        return "json_parse_error"
    if isinstance(exc, ValidationError):
        try:
            if any(err.get("type") == "json_invalid" for err in exc.errors()):
                return "json_parse_error"
        except Exception:
            pass
        return "schema_validation_error"
    return "json_parse_error"


class OllamaClient:
    """Thin HTTP wrapper around Ollama (supports local or remote GPU tunnel with transient retries)."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or OllamaConfig()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.config.base_url.rstrip("/"),
            timeout=self.config.timeout_seconds,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def is_available(self) -> bool:
        try:
            r = self._client.get("/api/tags", timeout=8.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _post_with_retry(
        self,
        path: str,
        *,
        json_payload: dict[str, Any],
        timeout: float | None = None,
    ) -> httpx.Response:
        max_net_retries = max(0, int(self.config.max_network_retries))
        last_exc: Exception | None = None
        for attempt in range(max_net_retries + 1):
            try:
                kwargs: dict[str, Any] = {"json": json_payload}
                if timeout is not None:
                    kwargs["timeout"] = timeout
                resp = self._client.post(path, **kwargs)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_net_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout) as exc:
                last_exc = exc
                if attempt < max_net_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise httpx.HTTPError(f"Failed POST {path} after retries.")

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        response_format: dict[str, Any] | str | None = None,
        max_output_tokens: int | None = None,
        think: bool | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        chosen_model = model or self.config.model
        use_think = self.config.think if think is None else think
        num_predict = (
            max_output_tokens
            if max_output_tokens is not None
            else self.config.verifier_max_output_tokens
        )
        eff_repeat_penalty = (
            repeat_penalty
            if repeat_penalty is not None
            else (self.config.verifier_repeat_penalty if use_think else self.config.advisor_repeat_penalty)
        )
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_ctx": self.config.num_ctx,
            "num_predict": num_predict,
        }
        if self.config.num_thread is not None:
            options["num_thread"] = self.config.num_thread
        if self.config.seed is not None:
            options["seed"] = self.config.seed
        if eff_repeat_penalty is not None:
            options["repeat_penalty"] = float(eff_repeat_penalty)

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "think": use_think,
            "options": options,
        }
        if response_format is not None:
            payload["format"] = response_format

        t0 = time.perf_counter()
        resp = self._post_with_retry("/api/chat", json_payload=payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        body = resp.json() or {}
        msg = body.get("message") or {}
        thinking_text, content = extract_think_and_content(msg)
        combined_out = f"{thinking_text}\n{content}".strip() if thinking_text else content
        rep_ratio, rep_suspected = measure_repetition_ratio(combined_out)

        prompt_eval_cnt = int(body.get("prompt_eval_count") or 0)
        eval_cnt = int(body.get("eval_count") or 0)
        raw_total_ns = body.get("total_duration")
        has_model_dur = isinstance(raw_total_ns, (int, float)) and raw_total_ns > 0
        model_dur_ms = round(float(raw_total_ns) / 1_000_000.0, 2) if has_model_dur else 0.0
        total_dur_ms = model_dur_ms if has_model_dur else latency_ms
        raw_eval_ns = body.get("eval_duration")
        eval_dur_ms = (
            round(float(raw_eval_ns) / 1_000_000.0, 2)
            if isinstance(raw_eval_ns, (int, float)) and raw_eval_ns > 0
            else 0.0
        )
        done_reason = str(body.get("done_reason") or "")
        return ChatResult(
            content=content,
            latency_ms=latency_ms,
            model=chosen_model,
            prompt_eval_count=prompt_eval_cnt,
            eval_count=eval_cnt,
            total_duration_ms=total_dur_ms,
            model_duration_ms=model_dur_ms,
            eval_duration_ms=eval_dur_ms,
            done_reason=done_reason,
            thinking_chars=len(thinking_text),
            repeat_ratio=rep_ratio,
            repetition_suspected=rep_suspected,
        )

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        response_model: type[TModel],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        think: bool | None = None,
        repeat_penalty: float | None = None,
    ) -> StructuredResult:
        """Invoke Ollama with Pydantic JSON Schema format and bounded schema-repair retry (without EOF token bloat)."""
        schema = response_model.model_json_schema()
        convo = list(messages)
        total_ms = 0.0
        total_prompt_tok = 0
        total_eval_tok = 0
        total_dur_ms = 0.0
        last_raw = ""
        last_err: str | None = None
        last_err_type: str | None = None
        last_attempt = 0
        max_retries = self.config.max_schema_retries
        attempt_logs: list[dict[str, Any]] = []

        for attempt in range(max_retries + 1):
            last_attempt = attempt
            res: ChatResult | None = None
            try:
                res = self.chat(
                    convo,
                    model=model,
                    response_format=schema,
                    max_output_tokens=max_output_tokens,
                    think=think,
                    repeat_penalty=repeat_penalty,
                )
                total_ms += res.latency_ms
                total_prompt_tok += res.prompt_eval_count
                total_eval_tok += res.eval_count
                total_dur_ms += res.total_duration_ms
                last_raw = res.content
                parsed = response_model.model_validate_json(res.content)
                overhead_ms = (
                    round(max(0.0, res.latency_ms - res.model_duration_ms), 2)
                    if res.model_duration_ms > 0
                    else 0.0
                )
                attempt_logs.append(
                    {
                        "attempt": attempt + 1,
                        "status": "ok",
                        "done_reason": res.done_reason,
                        "prompt_eval_count": res.prompt_eval_count,
                        "eval_count": res.eval_count,
                        "total_duration_ms": res.total_duration_ms,
                        "model_duration_ms": res.model_duration_ms,
                        "eval_duration_ms": res.eval_duration_ms,
                        "latency_ms": res.latency_ms,
                        "network_or_queue_overhead_ms": overhead_ms,
                        "raw_chars": len(res.content),
                        "content_chars": len(res.content),
                        "thinking_chars": res.thinking_chars,
                        "had_thinking": res.thinking_chars > 0,
                        "budget_exhausted_by_thinking": bool(
                            res.done_reason == "length" and res.thinking_chars > 0 and len(res.content) == 0
                        ),
                        "repeat_ratio": res.repeat_ratio,
                        "repetition_suspected": res.repetition_suspected,
                        "error_type": None,
                    }
                )
                return StructuredResult(
                    parsed=parsed,
                    raw_content=res.content,
                    retries_used=attempt,
                    latency_ms=round(total_ms, 2),
                    model=res.model,
                    prompt_eval_count=total_prompt_tok,
                    eval_count=total_eval_tok,
                    total_duration_ms=round(total_dur_ms, 2),
                    attempt_logs=attempt_logs,
                )
            except (ValidationError, ValueError, httpx.HTTPError) as exc:
                last_err = str(exc)
                last_err_type = _classify_structured_error(exc)
                hit_length_or_long_eof = (
                    (res is not None and res.done_reason == "length")
                    or len(last_raw) > 600
                )
                m_dur = res.model_duration_ms if res is not None else 0.0
                lat_val = res.latency_ms if res is not None else 0.0
                t_chars = res.thinking_chars if res is not None else 0
                d_reason = res.done_reason if res is not None else ""
                attempt_logs.append(
                    {
                        "attempt": attempt + 1,
                        "status": "failed",
                        "done_reason": d_reason,
                        "prompt_eval_count": res.prompt_eval_count if res is not None else 0,
                        "eval_count": res.eval_count if res is not None else 0,
                        "total_duration_ms": res.total_duration_ms if res is not None else 0.0,
                        "model_duration_ms": m_dur,
                        "eval_duration_ms": res.eval_duration_ms if res is not None else 0.0,
                        "latency_ms": lat_val,
                        "network_or_queue_overhead_ms": round(max(0.0, lat_val - m_dur), 2) if m_dur > 0 else 0.0,
                        "raw_chars": len(last_raw),
                        "content_chars": len(last_raw),
                        "thinking_chars": t_chars,
                        "had_thinking": t_chars > 0,
                        "budget_exhausted_by_thinking": bool(
                            d_reason == "length" and t_chars > 0 and len(last_raw) == 0
                        ),
                        "repeat_ratio": res.repeat_ratio if res is not None else 0.0,
                        "repetition_suspected": res.repetition_suspected if res is not None else False,
                        "error_type": last_err_type,
                        "omitted_broken_payload_on_retry": bool(hit_length_or_long_eof),
                    }
                )
                if attempt < max_retries and isinstance(exc, (ValidationError, ValueError)):
                    if hit_length_or_long_eof:
                        # Avoid re-injecting a 2,048-token truncated/looping JSON string back into context.
                        convo = [
                            *messages,
                            {
                                "role": "user",
                                "content": (
                                    "Your previous JSON output hit the token limit or exceeded field length bounds "
                                    f"({last_err[:240]}). Do NOT repeat text. Keep every string and array concise "
                                    "within schema maxLength/maxItems limits and return ONLY valid JSON."
                                ),
                            },
                        ]
                    else:
                        convo = [
                            *messages,
                            {"role": "assistant", "content": last_raw},
                            {
                                "role": "user",
                                "content": (
                                    "Your previous JSON failed schema validation:\n"
                                    f"{last_err[:400]}\nReturn ONLY valid JSON matching the schema."
                                ),
                            },
                        ]
                    continue
                break

        return StructuredResult(
            parsed=None,
            raw_content=last_raw,
            retries_used=last_attempt,
            latency_ms=round(total_ms, 2),
            model=model or self.config.model,
            prompt_eval_count=total_prompt_tok,
            eval_count=total_eval_tok,
            total_duration_ms=round(total_dur_ms, 2),
            error=last_err,
            error_type=last_err_type,
            attempt_logs=attempt_logs,
        )

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        chosen_model = model or self.config.embedding_model
        resp = self._post_with_retry(
            "/api/embed",
            json_payload={"model": chosen_model, "input": texts},
            timeout=max(120.0, self.config.timeout_seconds),
        )
        data = resp.json() or {}
        embs = data.get("embeddings")
        if not isinstance(embs, list) or len(embs) != len(texts):
            raise ValueError(
                f"Unexpected /api/embed response length: {len(embs) if isinstance(embs, list) else None}"
            )
        return [[float(v) for v in row] for row in embs]
