"""Prometheus-compatible metrics registry and request_id context propagation."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Final

PROMETHEUS_CONTENT_TYPE: Final = "text/plain; version=0.0.4; charset=utf-8"

DEFAULT_LATENCY_BUCKETS: Final[tuple[float, ...]] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    240.0,
)

DEFAULT_GROUNDING_BUCKETS: Final[tuple[float, ...]] = (
    0.0,
    0.25,
    0.5,
    0.7,
    0.8,
    0.9,
    0.95,
    1.0,
)

_REQUEST_ID_CTX: ContextVar[str | None] = ContextVar(
    "alphamacro_request_id", default=None
)


def get_request_id() -> str | None:
    """Return the active request_id bound to the current execution context."""
    return _REQUEST_ID_CTX.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """Bind ``request_id`` to the current execution context."""
    return _REQUEST_ID_CTX.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous ``request_id`` context value."""
    _REQUEST_ID_CTX.reset(token)


@contextmanager
def request_id_context(request_id: str | None) -> Iterator[None]:
    """Context manager that binds ``request_id`` for logs within its scope."""
    if not request_id:
        yield
        return
    token = set_request_id(request_id)
    try:
        yield
    finally:
        reset_request_id(token)


class RequestIdFilter(logging.Filter):
    """Inject active ``request_id`` from contextvars onto every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            record.request_id = get_request_id()
        return True


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(pairs: Sequence[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    joined = ",".join(f'{k}="{_escape_label(v)}"' for k, v in pairs)
    return f"{{{joined}}}"


def _format_float(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    return f"{value:g}"


class _CounterMetric:
    def __init__(self, name: str, help_text: str, label_names: tuple[str, ...]) -> None:
        self.name = name
        self.help_text = help_text
        self.label_names = label_names
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, labels: tuple[str, ...], amount: float = 1.0) -> None:
        self._values[labels] = self._values.get(labels, 0.0) + amount

    def clear(self) -> None:
        self._values.clear()

    def render(self, lines: list[str]) -> None:
        lines.append(f"# HELP {self.name} {self.help_text}")
        lines.append(f"# TYPE {self.name} counter")
        for label_vals, val in sorted(self._values.items()):
            pairs = list(zip(self.label_names, label_vals, strict=True))
            lines.append(f"{self.name}{_format_labels(pairs)} {_format_float(val)}")


class _HistogramMetric:
    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: tuple[str, ...],
        buckets: tuple[float, ...],
    ) -> None:
        self.name = name
        self.help_text = help_text
        self.label_names = label_names
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._sums: dict[tuple[str, ...], float] = {}
        self._totals: dict[tuple[str, ...], int] = {}

    def observe(self, labels: tuple[str, ...], value: float) -> None:
        if labels not in self._counts:
            self._counts[labels] = [0] * len(self.buckets)
            self._sums[labels] = 0.0
            self._totals[labels] = 0
        bucket_counts = self._counts[labels]
        for idx, bound in enumerate(self.buckets):
            if value <= bound:
                bucket_counts[idx] += 1
        self._sums[labels] += value
        self._totals[labels] += 1

    def clear(self) -> None:
        self._counts.clear()
        self._sums.clear()
        self._totals.clear()

    def render(self, lines: list[str]) -> None:
        lines.append(f"# HELP {self.name} {self.help_text}")
        lines.append(f"# TYPE {self.name} histogram")
        for label_vals in sorted(self._totals):
            base_pairs = list(zip(self.label_names, label_vals, strict=True))
            bucket_counts = self._counts[label_vals]
            for bound, count in zip(self.buckets, bucket_counts, strict=True):
                pairs = [*base_pairs, ("le", _format_float(bound))]
                lines.append(f"{self.name}_bucket{_format_labels(pairs)} {count}")
            inf_pairs = [*base_pairs, ("le", "+Inf")]
            total_count = self._totals[label_vals]
            lines.append(f"{self.name}_bucket{_format_labels(inf_pairs)} {total_count}")
            lines.append(
                f"{self.name}_sum{_format_labels(base_pairs)} "
                f"{_format_float(self._sums[label_vals])}"
            )
            lines.append(f"{self.name}_count{_format_labels(base_pairs)} {total_count}")


class MetricsRegistry:
    """Thread-safe in-process Prometheus metrics collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests = _CounterMetric(
            "alphamacro_requests_total",
            "Total engine requests processed by channel, category, and status.",
            ("channel", "category", "status"),
        )
        self._request_duration = _HistogramMetric(
            "alphamacro_request_duration_seconds",
            "End-to-end request duration in seconds.",
            ("channel", "category"),
            DEFAULT_LATENCY_BUCKETS,
        )
        self._llm_failures = _CounterMetric(
            "alphamacro_llm_failures_total",
            "Total LLM invocation failures by pipeline stage and error type.",
            ("stage", "error_type"),
        )
        self._llm_fallbacks = _CounterMetric(
            "alphamacro_llm_fallbacks_total",
            "Total times execution switched to a fallback LLM model.",
            ("stage", "fallback_model"),
        )
        self._grounding_scores = _HistogramMetric(
            "alphamacro_grounding_score",
            "Distribution of numeric grounding verification scores.",
            (),
            DEFAULT_GROUNDING_BUCKETS,
        )
        self._cache_requests = _CounterMetric(
            "alphamacro_cache_requests_total",
            "Cache lookup outcomes by cache class (hit, stale_hit, miss, error).",
            ("cache_class", "outcome"),
        )

    def record_request(
        self,
        *,
        channel: str,
        category: str,
        status: str,
        duration_s: float,
    ) -> None:
        clean_channel = channel or "unknown"
        clean_category = category or "UNKNOWN"
        clean_status = status or "error"
        with self._lock:
            self._requests.inc((clean_channel, clean_category, clean_status))
            self._request_duration.observe(
                (clean_channel, clean_category), max(0.0, duration_s)
            )

    def record_llm_failure(self, *, stage: str, error_type: str) -> None:
        with self._lock:
            self._llm_failures.inc((stage or "unknown", error_type or "Exception"))

    def record_llm_fallback(self, *, stage: str, fallback_model: str) -> None:
        with self._lock:
            self._llm_fallbacks.inc((stage or "unknown", fallback_model or "unknown"))

    def record_grounding_score(self, score: float | None) -> None:
        if score is None:
            return
        clamped = min(1.0, max(0.0, float(score)))
        with self._lock:
            self._grounding_scores.observe((), clamped)

    def record_cache_outcome(self, *, cache_class: str, outcome: str) -> None:
        with self._lock:
            self._cache_requests.inc((cache_class or "unknown", outcome or "unknown"))

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()
            self._request_duration.clear()
            self._llm_failures.clear()
            self._llm_fallbacks.clear()
            self._grounding_scores.clear()
            self._cache_requests.clear()

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            self._requests.render(lines)
            self._request_duration.render(lines)
            self._llm_failures.render(lines)
            self._llm_fallbacks.render(lines)
            self._grounding_scores.render(lines)
            self._cache_requests.render(lines)
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
