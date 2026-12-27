#!/opt/anaconda3/bin/python3
"""
gemini_client.py — Centralized Gemini Retry, Fallback & Stream Recovery Layer
==============================================================================
Provides unified, reliable Google Gemini invocation across the entire Aero Engine
AI codebase (`llm_gemini.py`, `memory_manager.py`, `tcn_rag_pipeline.py`,
`engine_context_manager.py`, `web_chat.py`, `conversation_summary.py`).

Reliability guarantees (Task 7):
  1. Detects transient Gemini errors (HTTP 503 UNAVAILABLE, 429 RESOURCE_EXHAUSTED,
     500/502/504, DEADLINE_EXCEEDED, timeouts, connection resets, stream drops)
     and retries automatically with exponential backoff + jitter and optional
     model fallback chain.
  2. Preserves the exact caller-supplied prompt (engine context, retrieved
     evidence, conversation history) across every retry attempt without
     re-running TCN inference or RAG retrieval.
  3. Handles interrupted streaming responses cleanly:
     - If an error occurs mid-stream after partial tokens were yielded, emits
       `{"type": "stream_reset", "reason": ..., "attempt": ...}` so the UI clears
       partial output without duplicating text before retrying cleanly.
     - If streaming repeatedly fails transiently, falls back seamlessly to
       retried non-streaming generation and emits the complete text once.
     - Never returns partial truncated text as a completed response, preventing
       duplicate or incomplete assistant messages from being persisted.
"""

from dataclasses import asdict, dataclass, field
import random
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple


DEFAULT_FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)

_TRANSIENT_CODE_MARKERS: Tuple[str, ...] = (
    "503",
    "unavailable",
    "overloaded",
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "500",
    "internal",
    "502",
    "bad gateway",
    "504",
    "deadline_exceeded",
    "gateway timeout",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "remoteprotocolerror",
    "remotedisconnected",
    "broken pipe",
    "eof occurred",
    "temporarily unavailable",
    "try again later",
    "stream interrupted",
)

_MODEL_UNAVAILABLE_MARKERS: Tuple[str, ...] = (
    "404",
    "not_found",
    "model not found",
    "is not found for api version",
)


@dataclass
class GeminiCallResult:
    """Structured result returned by `generate_content_with_retry`."""
    text: str
    model: str
    tokens: Dict[str, int] = field(default_factory=dict)
    attempts: int = 1
    retries: int = 0
    errors_encountered: List[str] = field(default_factory=list)
    used_fallback_model: bool = False
    used_non_stream_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_transient_gemini_error(exc: BaseException) -> bool:
    """Return True if `exc` looks like a transient 503/429/5xx/network/stream error."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _TRANSIENT_CODE_MARKERS)


def is_model_not_found_error(exc: BaseException) -> bool:
    """Return True if the selected model ID is unavailable/404 and should fall back."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code == 404:
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _MODEL_UNAVAILABLE_MARKERS)


def _extract_tokens(resp: Any) -> Dict[str, int]:
    usage = getattr(resp, "usage_metadata", None)
    return {
        "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
        "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        "total_tokens": int(getattr(usage, "total_token_count", 0) or 0),
    }


def _candidate_model_list(
    primary_model: str,
    fallback_models: Optional[Sequence[str]] = None,
) -> List[str]:
    fb = DEFAULT_FALLBACK_MODELS if fallback_models is None else fallback_models
    out = [primary_model]
    for m in fb:
        if m and m not in out:
            out.append(m)
    return out


def _backoff_seconds(
    attempt_idx: int,
    exc: BaseException,
    base_delay: float,
    max_delay: float,
) -> float:
    msg = str(exc).lower()
    is_rate_limit = ("429" in msg) or ("resource_exhausted" in msg)
    scale = 2.5 if is_rate_limit else 1.0
    delay = min(max_delay, base_delay * scale * (2 ** attempt_idx))
    jitter = random.uniform(0.0, min(0.5, delay * 0.25))
    return delay + jitter


def generate_content_with_retry(
    client: Any,
    model: str,
    contents: Any,
    config: Any,
    fallback_models: Optional[Sequence[str]] = None,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> GeminiCallResult:
    """
    Synchronously invoke `client.models.generate_content(...)` with centralized
    transient error retry (503/429/5xx/network) and model fallback.
    Preserves `contents` and `config` identically across every retry.
    """
    candidates = _candidate_model_list(model, fallback_models)
    errors: List[str] = []
    total_calls = 0
    last_exc: Optional[BaseException] = None

    for attempt in range(max_attempts):
        any_transient_this_round = False
        for m_idx, m_name in enumerate(candidates):
            total_calls += 1
            try:
                resp = client.models.generate_content(
                    model=m_name,
                    contents=contents,
                    config=config,
                )
                text = (getattr(resp, "text", None) or "").strip()
                if not text:
                    raise RuntimeError(f"Empty response text returned by Gemini model '{m_name}'.")
                return GeminiCallResult(
                    text=text,
                    model=m_name,
                    tokens=_extract_tokens(resp),
                    attempts=total_calls,
                    retries=max(0, total_calls - 1),
                    errors_encountered=errors,
                    used_fallback_model=(m_name != model),
                    used_non_stream_fallback=False,
                )
            except Exception as exc:
                last_exc = exc
                errors.append(f"attempt={attempt + 1} model={m_name}: {type(exc).__name__}: {str(exc)[:180]}")
                if is_model_not_found_error(exc):
                    # Try next fallback model immediately without sleeping
                    continue
                if is_transient_gemini_error(exc) or "Empty response text" in str(exc):
                    any_transient_this_round = True
                    # Back off briefly before trying next model / next attempt
                    if m_idx < len(candidates) - 1:
                        sleep_fn(min(1.0, base_delay * 0.5))
                    continue
                # Non-transient error (e.g. invalid API key / malformed request): fail fast
                raise

        if not any_transient_this_round:
            break
        if attempt < max_attempts - 1 and last_exc is not None:
            sleep_fn(_backoff_seconds(attempt, last_exc, base_delay=base_delay, max_delay=max_delay))

    raise RuntimeError(
        f"Gemini generation failed after {total_calls} call(s) across {candidates}. "
        f"Last error: {last_exc}"
    ) from last_exc


def stream_content_with_retry(
    client: Any,
    model: str,
    contents: Any,
    config: Any,
    fallback_models: Optional[Sequence[str]] = None,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 12.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[Dict[str, Any]]:
    """
    Stream Gemini output reliably with automatic recovery from transient 503 /
    mid-stream connection interruptions.

    Yields structured events:
      - `{"type": "delta", "text": "..."}`
      - `{"type": "stream_reset", "reason": "...", "attempt": int}`
            Emitted ONLY when a stream failed after producing partial chunks
            and a clean retry is starting, so callers/UI reset their display
            buffer without duplicating tokens.
      - `{"type": "stream_complete", "text": "...", "model": "...",
          "attempts": int, "retries": int, "used_fallback_model": bool,
          "used_non_stream_fallback": bool, "errors_encountered": [...]}`
            Guaranteed final event on success. Never emitted on partial failure,
            preventing incomplete assistant messages from being persisted.
    """
    candidates = _candidate_model_list(model, fallback_models)
    errors: List[str] = []
    total_calls = 0
    last_exc: Optional[BaseException] = None
    had_emitted_deltas = False

    for attempt in range(max_attempts):
        any_transient_this_round = False
        for m_idx, m_name in enumerate(candidates):
            total_calls += 1
            buf: List[str] = []
            emitted_this_call = False
            try:
                if had_emitted_deltas:
                    yield {
                        "type": "stream_reset",
                        "reason": "Transient Gemini interruption — retrying cleanly with preserved engine context and evidence.",
                        "attempt": total_calls,
                        "model": m_name,
                    }
                    had_emitted_deltas = False

                stream = client.models.generate_content_stream(
                    model=m_name,
                    contents=contents,
                    config=config,
                )
                for chunk in stream:
                    piece = getattr(chunk, "text", None)
                    if piece:
                        buf.append(piece)
                        emitted_this_call = True
                        had_emitted_deltas = True
                        yield {"type": "delta", "text": piece}

                full_text = "".join(buf).strip()
                if not full_text:
                    raise RuntimeError(f"Empty stream response from Gemini model '{m_name}'.")

                yield {
                    "type": "stream_complete",
                    "text": full_text,
                    "model": m_name,
                    "attempts": total_calls,
                    "retries": max(0, total_calls - 1),
                    "used_fallback_model": (m_name != model),
                    "used_non_stream_fallback": False,
                    "errors_encountered": errors,
                }
                return
            except Exception as exc:
                last_exc = exc
                errors.append(
                    f"stream_attempt={attempt + 1} model={m_name} partial={emitted_this_call}: "
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                )
                if is_model_not_found_error(exc):
                    continue
                if is_transient_gemini_error(exc) or "Empty stream response" in str(exc):
                    any_transient_this_round = True
                    if m_idx < len(candidates) - 1:
                        sleep_fn(min(1.0, base_delay * 0.5))
                    continue
                raise

        if not any_transient_this_round:
            break
        if attempt < max_attempts - 1 and last_exc is not None:
            sleep_fn(_backoff_seconds(attempt, last_exc, base_delay=base_delay, max_delay=max_delay))

    # Final safety net: try non-streaming generation once with preserved context
    try:
        if had_emitted_deltas:
            yield {
                "type": "stream_reset",
                "reason": "Streaming interrupted — recovering via reliable non-streaming Gemini call.",
                "attempt": total_calls + 1,
                "model": model,
            }
        res = generate_content_with_retry(
            client=client,
            model=model,
            contents=contents,
            config=config,
            fallback_models=fallback_models,
            max_attempts=2,
            base_delay=base_delay,
            max_delay=max_delay,
            sleep_fn=sleep_fn,
        )
        yield {"type": "delta", "text": res.text}
        yield {
            "type": "stream_complete",
            "text": res.text,
            "model": res.model,
            "attempts": total_calls + res.attempts,
            "retries": max(0, total_calls + res.attempts - 1),
            "used_fallback_model": res.used_fallback_model,
            "used_non_stream_fallback": True,
            "errors_encountered": errors + res.errors_encountered,
        }
        return
    except Exception as final_exc:
        raise RuntimeError(
            f"Gemini streaming and non-streaming recovery failed after {total_calls} stream attempt(s). "
            f"Last error: {final_exc}"
        ) from final_exc
