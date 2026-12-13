"""Contract tests for RuleStore across Memory, SQLite, and Redis backends."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr

from alphamacro.clock import FrozenClock
from alphamacro.config import StateSettings
from alphamacro.infra.state import StateBundle, build_state
from alphamacro.models import AlertOperator, AlertRule, StateBackend


def _make_bundle(
    backend: StateBackend, clock: FrozenClock, tmp_path: Path
) -> StateBundle:
    if backend is StateBackend.MEMORY:
        return build_state(
            StateSettings(backend=StateBackend.MEMORY, key_prefix="test:rules:"),
            clock=clock,
        )
    if backend is StateBackend.SQLITE:
        return build_state(
            StateSettings(
                backend=StateBackend.SQLITE,
                sqlite_path=tmp_path / "rules_contract.sqlite3",
                key_prefix="test:rules:",
            ),
            clock=clock,
        )
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    client = fakeredis.FakeRedis(decode_responses=True)
    return build_state(
        StateSettings(
            backend=StateBackend.REDIS,
            redis_url=SecretStr("redis://localhost:6379/0"),
            key_prefix="test:rules:",
        ),
        clock=clock,
        redis_client=client,
    )


@pytest.mark.parametrize(
    "backend",
    [StateBackend.MEMORY, StateBackend.SQLITE, StateBackend.REDIS],
)
async def test_rule_store_owner_isolation_upsert_limit_and_delete(
    backend: StateBackend, tmp_path: Path
) -> None:
    clock = FrozenClock(datetime(2026, 12, 1, 0, 0, tzinfo=UTC))
    bundle = _make_bundle(backend, clock, tmp_path)
    assert bundle.rules is not None
    rules = bundle.rules
    try:
        r_alice = AlertRule(
            rule_id="btc-high",
            coin_id="bitcoin",
            operator=AlertOperator.PRICE_GT,
            threshold=110000.0,
            owner="alice",
        )
        r_bob = AlertRule(
            rule_id="btc-high",
            coin_id="bitcoin",
            operator=AlertOperator.PRICE_LT,
            threshold=80000.0,
            owner="bob",
        )

        await rules.upsert(r_alice)
        await rules.upsert(r_bob)

        alice_list = await rules.list("alice")
        bob_list = await rules.list("bob")
        assert len(alice_list) == 1 and alice_list[0].threshold == 110000.0
        assert len(bob_list) == 1 and bob_list[0].threshold == 80000.0
        assert len(await rules.list_all()) == 2

        # Overwriting existing rule_id for same owner works even at max_rules=1
        r_alice_updated = r_alice.model_copy(update={"threshold": 115000.0})
        await rules.upsert(r_alice_updated, max_rules=1)
        assert (await rules.list("alice"))[0].threshold == 115000.0

        # Adding a second distinct rule_id when max_rules=1 raises ValueError
        with pytest.raises(ValueError, match="Maximum number of alert rules"):
            await rules.upsert(
                r_alice.model_copy(update={"rule_id": "eth-high"}),
                max_rules=1,
            )

        # Cross-owner delete must not affect Bob's rule with same rule_id
        assert await rules.delete("alice", "btc-high") is True
        assert await rules.delete("alice", "btc-high") is False
        assert await rules.list("alice") == []
        assert len(await rules.list("bob")) == 1
    finally:
        await bundle.aclose()
