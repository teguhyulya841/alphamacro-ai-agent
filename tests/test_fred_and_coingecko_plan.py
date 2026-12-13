"""Tests for Paket E: FRED macro tool, CoinGecko demo/pro plan, engine & prompts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from alphamacro.clock import FrozenClock
from alphamacro.config import Settings, StateSettings
from alphamacro.engine import AlphaMacroEngine
from alphamacro.exceptions import ConfigurationError, MarketDataError
from alphamacro.infra.caching import CachingFeed
from alphamacro.infra.http import create_async_client
from alphamacro.infra.state import build_state
from alphamacro.models import (
    CacheClass,
    ConfidenceLevel,
    Freshness,
    FreshnessPolicy,
    Observation,
    RouteQuery,
    StateBackend,
)
from alphamacro.prompts import build_system_prompt
from alphamacro.tools.coingecko import (
    COINGECKO_DEMO_BASE_URL,
    COINGECKO_PRO_BASE_URL,
    AsyncCoinGeckoClient,
    CoinGeckoClient,
    resolve_coingecko_config,
)
from alphamacro.tools.fred import (
    DEFAULT_FRED_SERIES,
    FRED_TOOL_NAME,
    AsyncFredClient,
    build_async_macro_data_tool,
    normalize_series_id,
)


def _clear_paket_e_env(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.delenv("COINGECKO_PLAN", raising=False)
    clean_env.delenv("FRED_API_KEY", raising=False)


# ---- Config: COINGECKO_PLAN & FRED_API_KEY ---------------------------------


def test_settings_coingecko_plan_and_fred_key_defaults(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _clear_paket_e_env(clean_env)
    clean_env.setenv("GOOGLE_API_KEY", "g-key")
    clean_env.setenv("TAVILY_API_KEY", "t-key")

    cfg = Settings.from_env(load_env=False)
    assert cfg.coingecko_plan == "demo"
    assert cfg.fred_api_key is None


def test_settings_coingecko_plan_normalized_and_validated(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _clear_paket_e_env(clean_env)
    clean_env.setenv("GOOGLE_API_KEY", "g-key")
    clean_env.setenv("TAVILY_API_KEY", "t-key")
    clean_env.setenv("COINGECKO_PLAN", "  PRO  ")

    cfg = Settings.from_env(load_env=False)
    assert cfg.coingecko_plan == "pro"

    clean_env.setenv("COINGECKO_PLAN", "   ")
    assert Settings.from_env(load_env=False).coingecko_plan == "demo"

    clean_env.setenv("COINGECKO_PLAN", "enterprise")
    with pytest.raises(ConfigurationError, match="COINGECKO_PLAN"):
        Settings.from_env(load_env=False)


def test_settings_fred_api_key_masked_and_registered_as_secret(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _clear_paket_e_env(clean_env)
    clean_env.setenv("GOOGLE_API_KEY", "g-key")
    clean_env.setenv("TAVILY_API_KEY", "t-key")
    clean_env.setenv("FRED_API_KEY", "fred-super-secret")

    cfg = Settings.from_env(load_env=False)
    assert cfg.fred_api_key is not None
    assert cfg.fred_api_key.get_secret_value() == "fred-super-secret"
    assert "fred-super-secret" not in repr(cfg)
    assert "fred-super-secret" in cfg.secrets()

    clean_env.setenv("FRED_API_KEY", "   ")
    assert Settings.from_env(load_env=False).fred_api_key is None


# ---- CoinGecko plan: demo vs pro headers & base URLs -----------------------


def test_resolve_coingecko_config_rejects_unknown_plan() -> None:
    with pytest.raises(ValueError, match="Unsupported CoinGecko plan"):
        resolve_coingecko_config("free", "key")


@pytest.mark.parametrize(
    ("plan", "expected_base", "expected_header", "unexpected_header"),
    [
        (
            "demo",
            COINGECKO_DEMO_BASE_URL,
            "x-cg-demo-api-key",
            "x-cg-pro-api-key",
        ),
        (
            "pro",
            COINGECKO_PRO_BASE_URL,
            "x-cg-pro-api-key",
            "x-cg-demo-api-key",
        ),
    ],
)
async def test_async_coingecko_client_plan_base_url_and_header_via_mock_transport(
    plan: str,
    expected_base: str,
    expected_header: str,
    unexpected_header: str,
) -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        payload = [{"id": "bitcoin", "symbol": "btc", "current_price": 97000.0}]
        return httpx.Response(200, content=json.dumps(payload))

    owned = AsyncCoinGeckoClient(
        api_key="cg-secret-123",
        plan=plan,
        cache_ttl=0,
    )
    try:
        assert owned.plan == plan
        assert owned.base_url == expected_base
        assert str(owned._client.base_url).rstrip("/") == expected_base
        assert owned._client.headers[expected_header] == "cg-secret-123"
        assert unexpected_header not in owned._client.headers
    finally:
        await owned.aclose()

    http_client = create_async_client(
        base_url=expected_base,
        transport=httpx.MockTransport(handler),
    )
    cg = AsyncCoinGeckoClient(
        http_client=http_client,
        api_key="cg-secret-123",
        plan=plan,
        cache_ttl=0,
    )
    try:
        snap = await cg.get_market_snapshot("bitcoin")
        assert snap["current_price"] == 97000.0
        assert len(seen_requests) == 1
        req = seen_requests[0]
        assert str(req.url).startswith(expected_base)
        assert req.headers[expected_header] == "cg-secret-123"
        assert unexpected_header not in req.headers
    finally:
        await cg.aclose()
        await http_client.aclose()


def test_sync_coingecko_client_plan_base_url_and_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CoinGeckoClient(api_key="pro-secret", plan="pro", cache_ttl=0)
    calls: list[str] = []

    class StubResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return [{"id": "bitcoin", "current_price": 100000.0}]

    def fake_get(url: str, **_kwargs: Any) -> StubResp:
        calls.append(url)
        return StubResp()

    try:
        monkeypatch.setattr(client._session, "get", fake_get)
        snap = client.get_market_snapshot("bitcoin")
        assert snap["current_price"] == 100000.0
        assert calls == [f"{COINGECKO_PRO_BASE_URL}/coins/markets"]
        assert client._session.headers["x-cg-pro-api-key"] == "pro-secret"
        assert "x-cg-demo-api-key" not in client._session.headers
    finally:
        client.close()


# ---- FRED Async Client & Tool ----------------------------------------------


def _build_fred_mock_handler(
    *,
    include_release_endpoints: bool = True,
    fail_observations_status: int | None = None,
    recorded: list[httpx.Request] | None = None,
):
    obs_by_series: dict[str, list[dict[str, str]]] = {
        "CPIAUCSL": [
            {
                "realtime_start": "2026-06-11",
                "date": "2026-05-01",
                "value": "321.465",
            },
            {
                "realtime_start": "2026-06-11",
                "date": "2026-04-01",
                "value": "320.612",
            },
            {
                "realtime_start": "2026-06-11",
                "date": "2025-05-01",
                "value": "312.680",
            },
        ],
        "FEDFUNDS": [
            {"realtime_start": "2026-06-02", "date": "2026-05-01", "value": "4.33"},
            {"realtime_start": "2026-05-02", "date": "2026-04-01", "value": "4.33"},
        ],
        "DGS10": [
            {"realtime_start": "2026-06-12", "date": "2026-06-12", "value": "."},
            {"realtime_start": "2026-06-11", "date": "2026-06-11", "value": "4.25"},
            {"realtime_start": "2026-06-10", "date": "2026-06-10", "value": "4.21"},
        ],
    }
    meta_by_series: dict[str, dict[str, Any]] = {
        "CPIAUCSL": {
            "id": "CPIAUCSL",
            "title": "Consumer Price Index for All Urban Consumers: All Items",
            "units": "Index 1982-1984=100",
            "frequency": "Monthly",
            "last_updated": "2026-06-11 07:32:02-05",
        },
        "FEDFUNDS": {
            "id": "FEDFUNDS",
            "title": "Federal Funds Effective Rate",
            "units": "Percent",
            "frequency": "Monthly",
            "last_updated": "2026-06-02 15:16:02-05",
        },
        "DGS10": {
            "id": "DGS10",
            "title": "10-Year Treasury Constant Maturity Rate",
            "units": "Percent",
            "frequency": "Daily",
            "last_updated": "2026-06-11 15:18:01-05",
        },
    }
    release_by_series: dict[str, dict[str, Any]] = {
        "CPIAUCSL": {
            "id": 10,
            "name": "Consumer Price Index",
            "link": "https://www.bls.gov/cpi/",
        },
        "FEDFUNDS": {
            "id": 18,
            "name": "H.15 Selected Interest Rates",
            "link": "https://www.federalreserve.gov/releases/h15/",
        },
        "DGS10": {
            "id": 18,
            "name": "H.15 Selected Interest Rates",
            "link": "https://www.federalreserve.gov/releases/h15/",
        },
    }
    release_dates_by_id: dict[str, str] = {
        "10": "2026-06-11",
        "18": "2026-06-11",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if recorded is not None:
            recorded.append(request)
        path = request.url.path
        series_id = request.url.params.get("series_id", "")

        if path.endswith("/series/observations"):
            if fail_observations_status is not None:
                return httpx.Response(fail_observations_status, text="error")
            rows = obs_by_series.get(series_id)
            if rows is None:
                return httpx.Response(404, text="not found")
            return httpx.Response(200, content=json.dumps({"observations": rows}))

        if path.endswith("/series"):
            meta = meta_by_series.get(series_id)
            if meta is None:
                return httpx.Response(404, text="not found")
            return httpx.Response(200, content=json.dumps({"seriess": [meta]}))

        if path.endswith("/series/release"):
            if not include_release_endpoints:
                return httpx.Response(404, text="not found")
            rel = release_by_series.get(series_id)
            if rel is None:
                return httpx.Response(404, text="not found")
            return httpx.Response(200, content=json.dumps({"releases": [rel]}))

        if path.endswith("/release/dates"):
            if not include_release_endpoints:
                return httpx.Response(404, text="not found")
            rel_id = request.url.params.get("release_id", "")
            rel_date = release_dates_by_id.get(rel_id)
            if rel_date is None:
                return httpx.Response(200, content=json.dumps({"release_dates": []}))
            return httpx.Response(
                200,
                content=json.dumps(
                    {"release_dates": [{"release_id": int(rel_id), "date": rel_date}]}
                ),
            )

        return httpx.Response(404, text="unknown path")

    return handler


@pytest.mark.parametrize("bad", ["", "../etc/passwd", "CPI?x=1", "a/b", "x" * 40])
def test_fred_normalize_series_id_rejects_invalid(bad: str) -> None:
    with pytest.raises(MarketDataError):
        normalize_series_id(bad)


async def test_fred_fetches_core_series_with_release_dates_and_skips_missing() -> None:
    clock = FrozenClock(datetime(2026, 6, 12, 10, 0, tzinfo=UTC))
    recorded: list[httpx.Request] = []
    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(_build_fred_mock_handler(recorded=recorded)),
    )
    fred = AsyncFredClient(
        api_key="fred-test-key",
        http_client=http_client,
        clock=clock,
        cache_ttl=0,
    )
    try:
        snapshots = await fred.get_core_macro_series(DEFAULT_FRED_SERIES)
        assert [s.series_id for s in snapshots] == ["CPIAUCSL", "FEDFUNDS", "DGS10"]

        cpi, fedfunds, dgs10 = snapshots
        assert cpi.value == 321.465
        assert cpi.observation_date == "2026-05-01"
        assert cpi.release_date == "2026-06-11"
        assert cpi.release_date_source == "release_dates"
        assert cpi.release_name == "Consumer Price Index"
        assert cpi.press_release_url == "https://www.bls.gov/cpi/"
        assert cpi.mom_pct == pytest.approx(((321.465 - 320.612) / 320.612) * 100.0)
        assert cpi.yoy_pct == pytest.approx(((321.465 - 312.680) / 312.680) * 100.0)

        assert fedfunds.value == 4.33
        assert fedfunds.release_date == "2026-06-11"

        # DGS10 had "." for 2026-06-12, so it must pick 2026-06-11 (4.25).
        assert dgs10.value == 4.25
        assert dgs10.observation_date == "2026-06-11"
        assert dgs10.change == pytest.approx(0.04)

        assert all(req.url.params.get("api_key") == "fred-test-key" for req in recorded)
        assert all(req.url.params.get("file_type") == "json" for req in recorded)
    finally:
        await fred.aclose()
        await http_client.aclose()


async def test_fred_falls_back_to_series_last_updated_when_release_missing() -> None:
    clock = FrozenClock(datetime(2026, 6, 12, 10, 0, tzinfo=UTC))
    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(
            _build_fred_mock_handler(include_release_endpoints=False)
        ),
    )
    fred = AsyncFredClient(
        api_key="fred-test-key",
        http_client=http_client,
        clock=clock,
        cache_ttl=0,
    )
    try:
        snap = await fred.get_series_snapshot("FEDFUNDS")
        assert snap.value == 4.33
        assert snap.release_date == "2026-06-02"
        assert snap.release_date_source == "series_last_updated"
    finally:
        await fred.aclose()
        await http_client.aclose()


async def test_fred_requires_api_key_without_network_call() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, content="{}")

    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(handler),
    )
    fred = AsyncFredClient(api_key=None, http_client=http_client, cache_ttl=0)
    try:
        with pytest.raises(MarketDataError, match="FRED_API_KEY"):
            await fred.get_series_snapshot("CPIAUCSL")
        assert called is False
    finally:
        await fred.aclose()
        await http_client.aclose()


async def test_fred_caching_and_stale_fallback() -> None:
    clock = FrozenClock(datetime(2026, 6, 12, 10, 0, tzinfo=UTC))
    bundle = build_state(StateSettings(backend=StateBackend.MEMORY), clock=clock)
    feed = CachingFeed(
        bundle.cache,
        bundle.locks,
        clock,
        policies={
            CacheClass.DAILY_CHART: FreshnessPolicy(fresh_ttl_s=60, stale_ttl_s=600)
        },
    )
    obs_calls = 0
    fail_upstream = False
    base_handler = _build_fred_mock_handler()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal obs_calls
        if request.url.path.endswith("/series/observations"):
            obs_calls += 1
        if fail_upstream:
            return httpx.Response(503, text="unavailable")
        return base_handler(request)

    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(handler),
    )
    fred = AsyncFredClient(
        api_key="fred-test-key",
        caching_feed=feed,
        http_client=http_client,
        clock=clock,
    )
    try:
        first = await fred.get_series_snapshot("DGS10")
        assert first.freshness is Freshness.FRESH
        assert obs_calls == 1

        second = await fred.get_series_snapshot("DGS10")
        assert second.value == first.value
        assert obs_calls == 1

        clock.advance(120.0)
        fail_upstream = True
        stale = await fred.get_series_snapshot("DGS10")
        await feed.aclose()
        assert stale.freshness is Freshness.STALE
        assert stale.age_s == 120.0
        assert stale.value == 4.25
    finally:
        await fred.aclose()
        await http_client.aclose()


@pytest.mark.parametrize(
    ("status", "expected_msg"),
    [
        (401, "Autentikasi FRED"),
        (404, "tidak ditemukan"),
        (429, "rate limit"),
        (500, "HTTP 500"),
    ],
)
async def test_fred_http_errors_mapped_without_leaking_api_key(
    status: int, expected_msg: str
) -> None:
    secret_key = "secret-fred-token-xyz"
    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(
            _build_fred_mock_handler(fail_observations_status=status)
        ),
    )
    fred = AsyncFredClient(
        api_key=secret_key,
        http_client=http_client,
        cache_ttl=0,
    )
    try:
        with pytest.raises(MarketDataError, match=expected_msg) as exc_info:
            await fred.get_series_snapshot("CPIAUCSL")
        assert secret_key not in str(exc_info.value)
    finally:
        await fred.aclose()
        await http_client.aclose()


async def test_fred_tool_emits_formatted_citations_and_observation() -> None:
    clock = FrozenClock(datetime(2026, 6, 12, 10, 0, tzinfo=UTC))
    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(_build_fred_mock_handler()),
    )
    fred = AsyncFredClient(
        api_key="fred-test-key",
        http_client=http_client,
        clock=clock,
        cache_ttl=0,
    )
    tool = build_async_macro_data_tool(fred)
    try:
        msg = await tool.ainvoke(
            {
                "name": FRED_TOOL_NAME,
                "args": {},
                "id": "fred-call-1",
                "type": "tool_call",
            }
        )
        assert isinstance(msg, ToolMessage)
        assert "CPIAUCSL" in msg.content
        assert "FEDFUNDS" in msg.content
        assert "DGS10" in msg.content
        assert "Official Release Date: 2026-06-11" in msg.content
        assert "https://fred.stlouisfed.org/series/CPIAUCSL" in msg.content
        assert isinstance(msg.artifact, Observation)
        assert msg.artifact.source == "fred"
        assert msg.artifact.entity == "CPIAUCSL,FEDFUNDS,DGS10"
        assert msg.artifact.metrics["CPIAUCSL"] == 321.465
        assert msg.artifact.metrics["FEDFUNDS"] == 4.33
        assert msg.artifact.metrics["DGS10"] == 4.25
    finally:
        await fred.aclose()
        await http_client.aclose()


async def test_fred_tool_returns_tool_error_when_key_missing() -> None:
    fred = AsyncFredClient(api_key=None, cache_ttl=0)
    tool = build_async_macro_data_tool(fred)
    try:
        msg = await tool.ainvoke(
            {
                "name": FRED_TOOL_NAME,
                "args": {"series_id": "CPIAUCSL"},
                "id": "fred-call-err",
                "type": "tool_call",
            }
        )
        assert isinstance(msg, ToolMessage)
        assert isinstance(msg.content, str)
        assert msg.content.startswith("TOOL ERROR:")
        assert "FRED_API_KEY" in msg.content
        assert msg.artifact is None
    finally:
        await fred.aclose()


# ---- Engine & Prompts integration ------------------------------------------


async def test_engine_registers_fred_tool_and_coingecko_pro_plan() -> None:
    settings = Settings(
        google_api_key="g-key",
        tavily_api_key="t-key",
        coingecko_api_key="cg-pro-key",
        coingecko_plan="pro",
        fred_api_key="fred-key",
    )

    class FakeRouter:
        async def aclassify(self, _query: str) -> RouteQuery:
            return RouteQuery(category="MACRO", reasoning="macro")

    engine = AlphaMacroEngine(
        settings,
        llm=object(),
        router=FakeRouter(),
    )
    try:
        tool_names = [getattr(t, "name", "") for t in engine.tools]
        assert FRED_TOOL_NAME in tool_names
        assert engine.market_client is not None
        assert engine.market_client.plan == "pro"
        assert engine.market_client.base_url == COINGECKO_PRO_BASE_URL
        assert engine.fred_client is not None
        assert engine.fred_client.has_api_key is True
    finally:
        await engine.aclose()

    no_fred_settings = Settings(google_api_key="g-key", tavily_api_key="t-key")
    engine_no_fred = AlphaMacroEngine(
        no_fred_settings,
        llm=object(),
        router=FakeRouter(),
    )
    try:
        assert engine_no_fred.fred_client is None
        assert FRED_TOOL_NAME not in [
            getattr(t, "name", "") for t in engine_no_fred.tools
        ]
        assert engine_no_fred.market_client is not None
        assert engine_no_fred.market_client.plan == "demo"
        assert engine_no_fred.market_client.base_url == COINGECKO_DEMO_BASE_URL
    finally:
        await engine_no_fred.aclose()


async def test_engine_grounding_verifies_fred_tool_observation() -> None:
    clock = FrozenClock(datetime(2026, 6, 12, 10, 0, tzinfo=UTC))
    http_client = create_async_client(
        base_url=AsyncFredClient.BASE_URL,
        transport=httpx.MockTransport(_build_fred_mock_handler()),
    )
    fred = AsyncFredClient(
        api_key="fred-test-key",
        http_client=http_client,
        clock=clock,
        cache_ttl=0,
    )
    tool = build_async_macro_data_tool(fred)
    try:
        tool_msg = await tool.ainvoke(
            {
                "name": FRED_TOOL_NAME,
                "args": {},
                "id": "fred-call-2",
                "type": "tool_call",
            }
        )
        settings = Settings(google_api_key="g-key", tavily_api_key="t-key")

        class FakeRouter:
            async def aclassify(self, _query: str) -> RouteQuery:
                return RouteQuery(category="MACRO", reasoning="macro")

        class FakeAgent:
            async def ainvoke(
                self, _payload: dict[str, Any], config: dict[str, Any] | None = None
            ) -> dict[str, Any]:
                return {
                    "messages": [
                        tool_msg,
                        AIMessage(
                            content=(
                                "Berdasarkan data resmi FRED (rilis 2026-06-11), "
                                "CPIAUCSL tercatat di 321.465 (+2.81% YoY), "
                                "FEDFUNDS di 4.33%, dan yield US Treasury 10Y (DGS10) "
                                "berada di 4.25%."
                            )
                        ),
                    ]
                }

        engine = AlphaMacroEngine(
            settings,
            llm=object(),
            tools=[tool],
            router=FakeRouter(),
            agent_factory=lambda _c, _d: FakeAgent(),
            clock=clock,
        )
        try:
            res = await engine.arun("Bagaimana kondisi CPI dan suku bunga AS?")
            assert FRED_TOOL_NAME in res.tools_used
            assert len(res.observations) == 1
            assert res.observations[0].source == "fred"
            assert res.grounding is not None
            assert res.grounding.score == 1.0
            assert res.confidence is not None
            assert res.confidence.level is ConfidenceLevel.HIGH
        finally:
            await engine.aclose()
    finally:
        await fred.aclose()
        await http_client.aclose()


def test_prompts_require_fred_tool_for_macro_and_full_research() -> None:
    macro_prompt = build_system_prompt("MACRO", "2026-06-12 10:00 WIB")
    full_prompt = build_system_prompt("FULL_RESEARCH", "2026-06-12 10:00 WIB")
    for prompt in (macro_prompt, full_prompt):
        assert FRED_TOOL_NAME in prompt
        assert "CPIAUCSL" in prompt
        assert "FEDFUNDS" in prompt
        assert "DGS10" in prompt
