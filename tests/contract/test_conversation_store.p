"""Contract tests for ConversationStore across Memory, SQLite, and Redis."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from alphamacro.clock import FrozenClock
from alphamacro.config import StateSettings
from alphamacro.infra.state import StateBundle, build_state
from alphamacro.models import ChatTurn, StateBackend


def _make_bundle(
    backend: StateBackend, clock: FrozenClock, tmp_path: Path
) -> StateBundle:
    if backend is StateBackend.MEMORY:
        return build_state(
            StateSettings(backend=StateBackend.MEMORY, key_prefix="test:conv:"),
            clock=clock,
        )
    if backend is StateBackend.SQLITE:
        return build_state(
            StateSettings(
                backend=StateBackend.SQLITE,
                sqlite_path=tmp_path / "conv_contract.sqlite3",
                key_prefix="test:conv:",
            ),
            clock=clock,
        )
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    client = fakeredis.FakeRedis(decode_responses=True)
    return build_state(
        StateSettings(
            backend=StateBackend.REDIS,
            redis_url="redis://localhost:6379/0",  # type: ignore[arg-type]
            key_prefix="test:conv:",
        ),
        clock=clock,
        redis_client=client,
    )


@pytest.mark.parametrize(
    "backend",
    [StateBackend.MEMORY, StateBackend.SQLITE, StateBackend.REDIS],
)
async def test_conversation_store_bounding_isolation_and_clear(
    backend: StateBackend, tmp_path: Path
) -> None:
    clock = FrozenClock(datetime(2026, 12, 1, 0, 0, tzinfo=UTC))
    bundle = _make_bundle(backend, clock, tmp_path)
    assert bundle.conversations is not None
    store = bundle.conversations
    try:
        assert await store.recent("user-a") == []

        for idx in range(5):
            role = "user" if idx % 2 == 0 else "assistant"
            await store.append(
                "user-a",
                ChatTurn(role=role, text=f"msg-{idx}", created_at=clock.now()),
                max_turns=3,
                ttl_s=1800,
            )
            clock.advance(1.0)

        await store.append(
            "user-b",
            ChatTurn(role="user", text="other-user", created_at=clock.now()),
            max_turns=3,
            ttl_s=1800,
        )

        recent_a = await store.recent("user-a", limit=8)
        assert [t.text for t in recent_a] == ["msg-2", "msg-3", "msg-4"]

        recent_b = await store.recent("user-b", limit=8)
        assert [t.text for t in recent_b] == ["other-user"]

        await store.clear("user-a")
        assert await store.recent("user-a") == []
        assert [t.text for t in await store.recent("user-b")] == ["other-user"]

        if backend is not StateBackend.REDIS:
            clock.advance(1801.0)
            assert await store.recent("user-b") == []
    finally:
        await bundle.aclose()
        