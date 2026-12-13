"""Lifecycle and error-handling tests for worker and api.server."""

from __future__ import annotations

import asyncio
import builtins
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from alphamacro import worker
from alphamacro.api import server
from alphamacro.api.auth import hash_key
from alphamacro.config import ApiSettings, Settings, StateSettings, WorkerSettings
from alphamacro.exceptions import ConfigurationError
from alphamacro.models import DigestSchedule, StateBackend


class _FakeStateBundle:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events if events is not None else []
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True
        self.events.append("state.aclose")


_DEFAULT_MARKET_CLIENT = object()


class _FakeEngine:
    def __init__(
        self,
        settings: Settings,
        *,
        state_bundle: Any = None,
        market_client: Any = _DEFAULT_MARKET_CLIENT,
        events: list[str] | None = None,
    ) -> None:
        self.settings = settings
        self.state = state_bundle
        self.market_client = market_client
        self.venue_validator = None
        self.audit = None
        self.events = events if events is not None else []
        self.aclosed = False
        self.closed = False

    async def aclose(self) -> None:
        self.aclosed = True
        self.events.append("engine.aclose")

    def close(self) -> None:
        self.closed = True
        self.events.append("engine.close")


class _FakeDelivery:
    def __init__(self, token: str, events: list[str]) -> None:
        self.token = token
        self.events = events
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True
        self.events.append("delivery.aclose")


class _FakeScheduler:
    def __init__(
        self,
        *,
        stop_event: asyncio.Event,
        events: list[str],
        stop_error: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        self.kwargs = kwargs
        self.stop_event = stop_event
        self.events = events
        self.stop_error = stop_error
        self.digests: list[DigestSchedule] = []
        self.started = False
        self.stopped = False

    def upsert_digest(self, schedule: DigestSchedule) -> DigestSchedule:
        self.digests.append(schedule)
        return schedule

    def start(self) -> None:
        self.started = True
        self.events.append("scheduler.start")
        self.stop_event.set()

    async def stop(self) -> None:
        self.stopped = True
        self.events.append("scheduler.stop")
        if self.stop_error is not None:
            raise self.stop_error


# ---- worker.py --------------------------------------------------------------


def test_worker_main_returns_0_on_clean_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _ok() -> None:
        return None

    monkeypatch.setattr(worker, "run_worker", _ok)
    assert worker.main() == 0


def test_worker_main_returns_2_on_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _fail() -> None:
        raise ConfigurationError("missing GOOGLE_API_KEY")

    monkeypatch.setattr(worker, "run_worker", _fail)
    assert worker.main() == 2
    assert "Configuration error: missing GOOGLE_API_KEY" in capsys.readouterr().err


def test_worker_main_returns_130_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _interrupt(_coro: Any) -> None:
        _coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(worker.asyncio, "run", _interrupt)
    assert worker.main() == 130


async def test_worker_lifecycle_starts_scheduler_and_closes_resources_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    logged: list[tuple[str, tuple[str, ...], bool]] = []
    stop_event = asyncio.Event()

    settings = Settings(
        google_api_key="g" * 12,
        tavily_api_key="t" * 12,
        log_level="DEBUG",
        log_format="json",
    )
    state_settings = StateSettings(
        backend=StateBackend.REDIS,
        redis_url=SecretStr("redis://secret-pass@redis:6379/0"),
    )
    worker_settings = WorkerSettings(
        telegram_token=SecretStr("123456:TEST_BOT_TOKEN_1234567890"),
        telegram_chat_id="998877",
        scheduler_poll_interval_s=15.0,
        digest_query="Daily BTC summary",
        digest_interval_s=3600,
    )

    state_bundle = _FakeStateBundle(events)
    created_schedulers: list[_FakeScheduler] = []

    monkeypatch.setattr(worker.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        worker.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(
        worker.WorkerSettings, "from_env", classmethod(lambda cls: worker_settings)
    )
    monkeypatch.setattr(
        worker,
        "configure_logging",
        lambda level, *, secrets, json_logs: logged.append(
            (level, tuple(secrets), json_logs)
        ),
    )
    monkeypatch.setattr(worker, "build_state", lambda _cfg: state_bundle)
    monkeypatch.setattr(
        worker,
        "AlphaMacroEngine",
        lambda cfg, state_bundle: _FakeEngine(
            cfg, state_bundle=state_bundle, events=events
        ),
    )
    monkeypatch.setattr(
        worker,
        "TelegramDeliveryClient",
        lambda token: _FakeDelivery(token, events),
    )

    def _make_scheduler(**kwargs: Any) -> _FakeScheduler:
        sched = _FakeScheduler(stop_event=stop_event, events=events, **kwargs)
        created_schedulers.append(sched)
        return sched

    monkeypatch.setattr(worker, "ResearchScheduler", _make_scheduler)

    await worker.run_worker(stop_event=stop_event)

    assert len(logged) == 1
    level, secrets, json_logs = logged[0]
    assert level == "DEBUG"
    assert json_logs is True
    assert "redis://secret-pass@redis:6379/0" in secrets
    assert "123456:TEST_BOT_TOKEN_1234567890" in secrets

    sched = created_schedulers[0]
    assert sched.started is True
    assert sched.stopped is True
    assert sched.kwargs["default_chat_id"] == "998877"
    assert sched.kwargs["poll_interval_s"] == 15.0
    assert sched.digests == [
        DigestSchedule(
            digest_id="scheduled-market-digest",
            query="Daily BTC summary",
            interval_s=3600,
        )
    ]
    assert events == [
        "scheduler.start",
        "scheduler.stop",
        "delivery.aclose",
        "engine.aclose",
        "state.aclose",
    ]


async def test_worker_without_token_or_digest_skips_delivery_and_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stop_event = asyncio.Event()

    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    worker_settings = WorkerSettings(telegram_token=None, digest_query=None)

    created_schedulers: list[_FakeScheduler] = []

    monkeypatch.setattr(worker.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        worker.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(
        worker.WorkerSettings, "from_env", classmethod(lambda cls: worker_settings)
    )
    monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker, "build_state", lambda _cfg: _FakeStateBundle(events))
    monkeypatch.setattr(
        worker,
        "AlphaMacroEngine",
        lambda cfg, state_bundle: _FakeEngine(
            cfg, state_bundle=state_bundle, events=events
        ),
    )
    monkeypatch.setattr(
        worker,
        "TelegramDeliveryClient",
        lambda _token: pytest.fail("TelegramDeliveryClient should not be created"),
    )

    def _make_scheduler(**kwargs: Any) -> _FakeScheduler:
        sched = _FakeScheduler(stop_event=stop_event, events=events, **kwargs)
        created_schedulers.append(sched)
        return sched

    monkeypatch.setattr(worker, "ResearchScheduler", _make_scheduler)

    await worker.run_worker(stop_event=stop_event)

    assert created_schedulers[0].kwargs["delivery"] is None
    assert created_schedulers[0].digests == []
    assert events == [
        "scheduler.start",
        "scheduler.stop",
        "engine.aclose",
        "state.aclose",
    ]


async def test_worker_closes_resources_when_market_client_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    worker_settings = WorkerSettings()

    monkeypatch.setattr(worker.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        worker.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(
        worker.WorkerSettings, "from_env", classmethod(lambda cls: worker_settings)
    )
    monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker, "build_state", lambda _cfg: _FakeStateBundle(events))
    monkeypatch.setattr(
        worker,
        "AlphaMacroEngine",
        lambda cfg, state_bundle: _FakeEngine(
            cfg, state_bundle=state_bundle, market_client=None, events=events
        ),
    )

    with pytest.raises(RuntimeError, match="AsyncCoinGeckoClient"):
        await worker.run_worker(stop_event=asyncio.Event())

    assert events == ["engine.aclose", "state.aclose"]


async def test_worker_closes_remaining_resources_if_scheduler_stop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stop_event = asyncio.Event()
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    worker_settings = WorkerSettings(
        telegram_token=SecretStr("123456:TEST_BOT_TOKEN_1234567890"),
    )

    monkeypatch.setattr(worker.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        worker.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(
        worker.WorkerSettings, "from_env", classmethod(lambda cls: worker_settings)
    )
    monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker, "build_state", lambda _cfg: _FakeStateBundle(events))
    monkeypatch.setattr(
        worker,
        "AlphaMacroEngine",
        lambda cfg, state_bundle: _FakeEngine(
            cfg, state_bundle=state_bundle, events=events
        ),
    )
    monkeypatch.setattr(
        worker,
        "TelegramDeliveryClient",
        lambda token: _FakeDelivery(token, events),
    )
    monkeypatch.setattr(
        worker,
        "ResearchScheduler",
        lambda **kwargs: _FakeScheduler(
            stop_event=stop_event,
            events=events,
            stop_error=RuntimeError("stop boom"),
            **kwargs,
        ),
    )

    with pytest.raises(RuntimeError, match="stop boom"):
        await worker.run_worker(stop_event=stop_event)

    assert events == [
        "scheduler.start",
        "scheduler.stop",
        "delivery.aclose",
        "engine.aclose",
        "state.aclose",
    ]


# ---- api/server.py ----------------------------------------------------------


def test_server_main_returns_2_on_settings_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _fail(cls: Any) -> Any:
        raise ConfigurationError("missing API_KEY_HASHES")

    monkeypatch.setattr(server.Settings, "from_env", classmethod(_fail))
    assert server.main() == 2
    assert "Configuration error: missing API_KEY_HASHES" in capsys.readouterr().err


def test_server_main_returns_2_when_uvicorn_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    api_settings = ApiSettings(api_key_hashes={"admin": hash_key("secret")})
    state_settings = StateSettings(backend=StateBackend.MEMORY)

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        server.ApiSettings, "from_env", classmethod(lambda cls: api_settings)
    )
    monkeypatch.setattr(
        server.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )

    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "uvicorn":
            raise ImportError("No module named 'uvicorn'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    assert server.main() == 2
    assert "pip install -e" in capsys.readouterr().err


def test_server_main_returns_2_on_build_state_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    api_settings = ApiSettings(api_key_hashes={"admin": hash_key("secret")})
    state_settings = StateSettings(backend=StateBackend.MEMORY)

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        server.ApiSettings, "from_env", classmethod(lambda cls: api_settings)
    )
    monkeypatch.setattr(
        server.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(server, "configure_logging", lambda *_a, **_kw: None)

    def _fail_state(_cfg: StateSettings) -> Any:
        raise ConfigurationError("redis package missing")

    monkeypatch.setattr(server, "build_state", _fail_state)

    assert server.main() == 2
    assert "Configuration error: redis package missing" in capsys.readouterr().err


def test_server_main_wires_lifespan_and_runs_uvicorn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    api_settings = ApiSettings(
        api_key_hashes={"admin": hash_key("secret")},
        host="0.0.0.0",  # noqa: S104
        port=9001,
    )
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    state_bundle = _FakeStateBundle(events)
    engine = _FakeEngine(settings, state_bundle=state_bundle, events=events)

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        server.ApiSettings, "from_env", classmethod(lambda cls: api_settings)
    )
    monkeypatch.setattr(
        server.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(server, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "build_state", lambda _cfg: state_bundle)
    monkeypatch.setattr("alphamacro.engine.AlphaMacroEngine", lambda *_a, **_kw: engine)

    uvicorn_calls: list[dict[str, Any]] = []

    def _fake_uvicorn_run(app: Any, **kwargs: Any) -> None:
        uvicorn_calls.append(kwargs)
        with TestClient(app) as client:
            resp = client.get("/healthz")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=_fake_uvicorn_run))

    assert server.main() == 0
    assert uvicorn_calls == [{"host": "0.0.0.0", "port": 9001, "log_config": None}]  # noqa: S104
    assert events == ["engine.aclose", "state.aclose", "engine.close"]


def test_server_main_cleans_up_if_uvicorn_fails_before_lifespan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    api_settings = ApiSettings(api_key_hashes={"admin": hash_key("secret")})
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    state_bundle = _FakeStateBundle(events)
    engine = _FakeEngine(settings, state_bundle=state_bundle, events=events)

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        server.ApiSettings, "from_env", classmethod(lambda cls: api_settings)
    )
    monkeypatch.setattr(
        server.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(server, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "build_state", lambda _cfg: state_bundle)
    monkeypatch.setattr("alphamacro.engine.AlphaMacroEngine", lambda *_a, **_kw: engine)

    def _failing_run(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("address already in use")

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=_failing_run))

    with pytest.raises(OSError, match="address already in use"):
        server.main()

    assert events == ["engine.close", "state.aclose"]


def test_server_main_cleans_up_if_create_app_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    settings = Settings(google_api_key="g" * 12, tavily_api_key="t" * 12)
    api_settings = ApiSettings(api_key_hashes={"admin": hash_key("secret")})
    state_settings = StateSettings(backend=StateBackend.MEMORY)
    state_bundle = _FakeStateBundle(events)
    engine = _FakeEngine(settings, state_bundle=state_bundle, events=events)

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        server.ApiSettings, "from_env", classmethod(lambda cls: api_settings)
    )
    monkeypatch.setattr(
        server.StateSettings, "from_env", classmethod(lambda cls: state_settings)
    )
    monkeypatch.setattr(server, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "build_state", lambda _cfg: state_bundle)
    monkeypatch.setattr("alphamacro.engine.AlphaMacroEngine", lambda *_a, **_kw: engine)
    monkeypatch.setattr(
        "alphamacro.api.app.create_app",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("app init boom")),
    )

    with pytest.raises(RuntimeError, match="app init boom"):
        server.main()

    assert events == ["engine.close", "state.aclose"]
