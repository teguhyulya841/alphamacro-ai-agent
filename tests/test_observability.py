"""Tests for Prometheus metrics, request_id context propagation, and /metrics."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from alphamacro.api.app import create_app
from alphamacro.api.auth import generate_key
from alphamacro.clock import FrozenClock
from alphamacro.config import ApiSettings, StateSettings
from alphamacro.engine import AlphaMacroEngine
from alphamacro.infra.caching import CachingFeed
from alphamacro.infra.state import build_state
from alphamacro.logging_config import configure_logging
from alphamacro.models import (
    AgentResult,
    CacheClass,
    FreshnessPolicy,
    RouteQuery,
    StateBackend,
)
from alphamacro.observability import (
    METRICS,
    MetricsRegistry,
    get_request_id,
    request_id_context,
)
from tests.conftest import make_message as msg


@pytest.fixture(autouse=True)
def reset_metrics_and_logging():
    METRICS.reset()
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    METRICS.reset()
    root.handlers[:], root.level = handlers, level


def test_metrics_registry_renders_prometheus_exposition():
    reg = MetricsRegistry()
    reg.record_request(channel="api", category="MACRO", status="ok", duration_s=1.25)
    reg.record_llm_failure(stage="agent", error_type="TimeoutError")
    reg.record_llm_fallback(stage="agent", fallback_model="gemini-fallback")
    reg.record_grounding_score(0.92)
    reg.record_cache_outcome(cache_class="markets", outcome="hit")

    output = reg.render()
    assert "# TYPE alphamacro_requests_total counter" in output
    assert (
        'alphamacro_requests_total{channel="api",category="MACRO",status="ok"} 1'
        in output
    )
    assert "# TYPE alphamacro_request_duration_seconds histogram" in output
    assert (
        'alphamacro_request_duration_seconds_count{channel="api",category="MACRO"} 1'
        in output
    )
    assert (
        'alphamacro_llm_failures_total{stage="agent",error_type="TimeoutError"} 1'
        in output
    )
    assert (
        "alphamacro_llm_fallbacks_total"
        '{stage="agent",fallback_model="gemini-fallback"} 1' in output
    )
    assert "alphamacro_grounding_score_count 1" in output
    assert (
        'alphamacro_cache_requests_total{cache_class="markets",outcome="hit"} 1'
        in output
    )


def test_request_id_context_injects_into_json_logs(capsys):
    configure_logging("INFO", json_logs=True)
    log = logging.getLogger("alphamacro.obs_test")

    assert get_request_id() is None
    with request_id_context("req-abc-12345"):
        assert get_request_id() == "req-abc-12345"
        log.info("inside request")
    assert get_request_id() is None

    line = capsys.readouterr().err.strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["request_id"] == "req-abc-12345"
    assert payload["message"] == "inside request"


async def test_caching_feed_records_hit_stale_and_miss_metrics():
    clock = FrozenClock(datetime(2026, 12, 1, 0, 0, tzinfo=UTC))
    bundle = build_state(StateSettings(backend=StateBackend.MEMORY), clock=clock)
    feed = CachingFeed(
        bundle.cache,
        bundle.locks,
        clock,
        policies={CacheClass.TICKER: FreshnessPolicy(fresh_ttl_s=10, stale_ttl_s=60)},
    )

    async def fetcher():
        return {"price": 100}

    # 1. Miss
    await feed.get_or_fetch(
        key="btc", cache_class=CacheClass.TICKER, source="cg", fetcher=fetcher
    )
    # 2. Fresh hit
    await feed.get_or_fetch(
        key="btc", cache_class=CacheClass.TICKER, source="cg", fetcher=fetcher
    )
    # 3. Stale hit
    clock.advance(20.0)
    await feed.get_or_fetch(
        key="btc", cache_class=CacheClass.TICKER, source="cg", fetcher=fetcher
    )
    await feed.aclose()

    rendered = METRICS.render()
    assert (
        'alphamacro_cache_requests_total{cache_class="ticker",outcome="miss"} 1'
        in rendered
    )
    assert (
        'alphamacro_cache_requests_total{cache_class="ticker",outcome="hit"} 1'
        in rendered
    )
    assert (
        'alphamacro_cache_requests_total{cache_class="ticker",outcome="stale_hit"} 1'
        in rendered
    )


async def test_engine_records_metrics_and_propagates_request_id(settings, capsys):
    configure_logging("INFO", json_logs=True)

    class StubRouter:
        def classify(self, _q: str) -> RouteQuery:
            return RouteQuery(category="MACRO", reasoning="test")

    class StubAgent:
        def invoke(self, _payload, config=None):
            return {
                "messages": [
                    msg("tool", "CPI = 3.2%", name="tavily_search"),
                    msg("ai", "Inflasi CPI berada pada 3.2%."),
                ]
            }

    engine = AlphaMacroEngine(
        settings,
        llm=SimpleNamespace(),
        tools=[],
        router=StubRouter(),
        agent_factory=lambda _c, _n: StubAgent(),
    )
    await engine.arun("Cek CPI", channel="api", request_id="trace-xyz-99")

    lines = [
        json.loads(line)
        for line in capsys.readouterr().err.strip().splitlines()
        if line.strip()
    ]
    assert any(entry.get("request_id") == "trace-xyz-99" for entry in lines)

    rendered = METRICS.render()
    assert (
        'alphamacro_requests_total{channel="api",category="MACRO",status="ok"} 1'
        in rendered
    )
    assert "alphamacro_grounding_score_count 1" in rendered


def test_metrics_endpoint_requires_auth_and_returns_prometheus_text():
    key, key_hash = generate_key()

    class StubEngine:
        market_client = None

        def run(self, query, **kwargs):
            METRICS.record_request(
                channel="api", category="MACRO", status="ok", duration_s=0.1
            )
            return AgentResult(
                query, "MACRO", "r", "now", "ok", request_id="r1", model="m"
            )

    app = create_app(
        StubEngine(),
        ApiSettings(api_key_hashes=f"prom:{key_hash}:read"),
    )
    client = TestClient(app)

    assert client.get("/metrics").status_code == 401
    client.post("/v1/analyze", json={"query": "cpi?"}, headers={"X-API-Key": key})

    res = client.get("/metrics", headers={"X-API-Key": key})
    assert res.status_code == 200
    assert "text/plain" in res.headers["content-type"]
    assert "alphamacro_requests_total" in res.text
