"""Contract tests for CacheStore across Memory, SQLite, and Redis backends."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr

from alphamacro.clock import FrozenClock
from alphamacro.config import StateSettings
from alphamacro.infra.state import StateBundle, build_state
from alphamacro.models import CacheClass, CacheEntry, StateBackend


def _make_bundle(
    backend: StateBackend, clock: FrozenClock, tmp_path: Path
) -> StateBundle:
    if backend is StateBackend.MEMORY:
        return build_state(
            StateSettings(backend=StateBackend.MEMORY, key_prefix="test:cache:"),
            clock=clock,
        )
    if backend is StateBackend.SQLITE:
        return build_state(
            StateSettings(
                backend=StateBackend.SQLITE,
                sqlite_path=tmp_path / "cache_contract.sqlite3",
                key_prefix="test:cache:",
            ),
            clock=clock,
        )
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    client = fakeredis.FakeRedis(decode_responses=True)
    return build_state(
        StateSettings(
            backend=StateBackend.REDIS,
            redis_url=SecretStr("redis://localhost:6379/0"),
            key_prefix="test:cache:",
        ),
        clock=clock,
        redis_client=client,
    )


@pytest.mark.parametrize(
    "backend",
    [StateBackend.MEMORY, StateBackend.SQLITE, StateBackend.REDIS],
)
async def test_cache_store_put_get_overwrite_and_ttl(
    backend: StateBackend, tmp_path: Path
) -> None:
    clock = FrozenClock(datetime(2026, 12, 1, 0, 0, tzinfo=UTC))
    bundle = _make_bundle(backend, clock, tmp_path)
    try:
        assert await bundle.cache.get("missing") is None

        entry = CacheEntry(
            key="markets:btc",
            cache_class=CacheClass.MARKETS,
            value={"price": 100000.0},
            fetched_at=clock.now(),
            source="coingecko",
        )
        await bundle.cache.put(entry, retain_s=60)

        hit = await bundle.cache.get("markets:btc")
        assert hit is not None
        assert hit.value == {"price": 100000.0}
        assert hit.source == "coingecko"

        # Overwrite existing key
        updated = CacheEntry(
            key="markets:btc",
            cache_class=CacheClass.MARKETS,
            value={"price": 101500.0},
            fetched_at=clock.now(),
            source="coingecko",
        )
        await bundle.cache.put(updated, retain_s=60)
        hit2 = await bundle.cache.get("markets:btc")
        assert hit2 is not None
        assert hit2.value == {"price": 101500.0}

        # Advance clock past retain_s -> entry expires
        if backend is not StateBackend.REDIS:
            clock.advance(61.0)
            assert await bundle.cache.get("markets:btc") is None
        else:
            # Zero retain_s deletes immediately on Redis
            await bundle.cache.put(updated, retain_s=0)
            assert await bundle.cache.get("markets:btc") is None
    finally:
        await bundle.aclose()
