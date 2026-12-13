"""Deterministic threshold alert evaluator & async digest scheduler."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any

from pydantic import AwareDatetime, ValidationError

from alphamacro.audit import AuditLog
from alphamacro.clock import SystemClock
from alphamacro.delivery.telegram import (
    TelegramDeliveryClient,
    format_alert_message,
    format_digest_message,
)
from alphamacro.infra.state import StateBundle
from alphamacro.models import (
    AgentResult,
    AlertEvent,
    AlertOperator,
    AlertRule,
    CacheClass,
    CacheEntry,
    CrossValidationReport,
    DeliveryReceipt,
    DigestSchedule,
)
from alphamacro.ports import Clock
from alphamacro.tools.coingecko import AsyncCoinGeckoClient
from alphamacro.tools.technical import async_fetch_snapshot
from alphamacro.tools.venues import MultiVenueValidator

logger = logging.getLogger(__name__)

_LEGACY_RULES_CACHE_KEY = "scheduler:rules"
_MIGRATION_DONE_CACHE_KEY = "scheduler:rules:migrated"
_RULES_RETAIN_S = 86400 * 365
_DIGEST_RETAIN_S = 86400 * 30
_BACKOFF_BASE_S = 60.0


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def evaluate_alert_rule(
    rule: AlertRule,
    *,
    snapshot: dict[str, Any] | None,
    indicator_snapshot: dict[str, Any] | None = None,
    cross_validation: CrossValidationReport | None = None,
    now: AwareDatetime,
) -> AlertEvent | None:
    """Evaluate a single AlertRule purely against observed numeric metrics."""
    if not rule.enabled:
        return None

    observed: float | None = None
    triggered = False
    summary = ""

    op = rule.operator
    if op in (AlertOperator.PRICE_GT, AlertOperator.PRICE_LT) and snapshot:
        raw = snapshot.get("current_price")
        if raw is not None:
            observed = float(raw)
            triggered = (
                observed > rule.threshold
                if op is AlertOperator.PRICE_GT
                else observed < rule.threshold
            )
            direction = (
                "menembus di atas" if op is AlertOperator.PRICE_GT else "turun di bawah"
            )
            summary = (
                f"Harga {rule.coin_id} (${observed:,.2f}) {direction} "
                f"ambang ${rule.threshold:,.2f}."
            )
    elif op in (AlertOperator.CHANGE_24H_GT, AlertOperator.CHANGE_24H_LT) and snapshot:
        raw = snapshot.get("price_change_percentage_24h")
        if raw is not None:
            observed = float(raw)
            triggered = (
                observed > rule.threshold
                if op is AlertOperator.CHANGE_24H_GT
                else observed < rule.threshold
            )
            direction = (
                "naik melebihi"
                if op is AlertOperator.CHANGE_24H_GT
                else "turun di bawah"
            )
            summary = (
                f"Perubahan 24H {rule.coin_id} ({observed:+.2f}%) {direction} "
                f"{rule.threshold:+.2f}%."
            )
    elif op in (AlertOperator.RSI_GT, AlertOperator.RSI_LT) and indicator_snapshot:
        raw = indicator_snapshot.get("rsi14")
        if raw is not None:
            observed = float(raw)
            triggered = (
                observed > rule.threshold
                if op is AlertOperator.RSI_GT
                else observed < rule.threshold
            )
            direction = "di atas" if op is AlertOperator.RSI_GT else "di bawah"
            summary = (
                f"RSI(14) daily {rule.coin_id} ({observed:.2f}) berada {direction} "
                f"{rule.threshold:.2f}."
            )
    elif op is AlertOperator.SPREAD_GT and cross_validation is not None:
        observed = float(cross_validation.max_spread_pct)
        triggered = observed > rule.threshold
        summary = (
            f"Spread antar-venue {rule.coin_id} mencapai {observed:.2f}% "
            f"(batas {rule.threshold:.2f}%)."
        )

    if not triggered or observed is None:
        return None

    return AlertEvent(
        rule_id=rule.rule_id,
        coin_id=rule.coin_id,
        operator=rule.operator,
        threshold=rule.threshold,
        observed_value=round(observed, 6),
        triggered_at=now,
        summary=summary,
        cross_validation=cross_validation,
    )


class ResearchScheduler:
    """Coordinates threshold alerts and periodic digests with distributed locks."""

    def __init__(
        self,
        *,
        engine: Any,
        market_client: AsyncCoinGeckoClient,
        delivery: TelegramDeliveryClient | None = None,
        default_chat_id: str | None = None,
        venue_validator: MultiVenueValidator | None = None,
        state_bundle: StateBundle | None = None,
        clock: Clock | None = None,
        audit: AuditLog | None = None,
        poll_interval_s: float = 60.0,
        max_rules: int = 200,
    ) -> None:
        self._engine = engine
        self._market = market_client
        self._delivery = delivery
        self._chat_id = default_chat_id
        self._validator = venue_validator
        self._state = state_bundle
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._audit = audit
        self._poll_interval_s = poll_interval_s
        self._max_rules = max(1, max_rules)

        self._rules: dict[tuple[str, str], AlertRule] = {}
        self._digests: dict[str, DigestSchedule] = {}
        self._last_fired_epoch: dict[tuple[str, str], float] = {}
        self._last_digest_epoch: dict[str, float] = {}
        self._digest_backoff_state: dict[str, tuple[int, float]] = {}
        self._migrated_legacy_rules = False
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # -- rule & digest management -----------------------------------------

    def upsert_rule(self, rule: AlertRule) -> AlertRule:
        key = (rule.owner, rule.rule_id)
        owner_count = sum(1 for (own, _) in self._rules if own == rule.owner)
        if key not in self._rules and owner_count >= self._max_rules:
            raise ValueError(
                f"Maximum number of alert rules ({self._max_rules}) reached."
            )
        self._rules[key] = rule
        return rule

    def remove_rule(self, rule_id: str, *, owner: str = "default") -> bool:
        return self._rules.pop((owner, rule_id), None) is not None

    def list_rules(self, *, owner: str | None = None) -> list[AlertRule]:
        if owner is None:
            return list(self._rules.values())
        return [r for (own, _), r in self._rules.items() if own == owner]

    def _rule_store(self) -> Any | None:
        if self._state is None:
            return None
        return getattr(self._state, "rules", None)

    async def _ensure_legacy_rules_migrated(self) -> None:
        if self._migrated_legacy_rules or self._state is None:
            return
        rule_store = self._rule_store()
        if rule_store is None:
            self._migrated_legacy_rules = True
            return

        done = await self._state.cache.get(_MIGRATION_DONE_CACHE_KEY)
        if done is not None:
            self._migrated_legacy_rules = True
            return

        lease = await self._state.locks.acquire("scheduler:rules:migrate", ttl_s=30)
        if lease is None:
            return
        try:
            done_again = await self._state.cache.get(_MIGRATION_DONE_CACHE_KEY)
            if done_again is not None:
                self._migrated_legacy_rules = True
                return

            legacy_entry = await self._state.cache.get(_LEGACY_RULES_CACHE_KEY)
            migrated_count = 0
            if legacy_entry is not None and isinstance(legacy_entry.value, dict):
                for rule_id, raw_rule in legacy_entry.value.items():
                    try:
                        parsed = AlertRule.model_validate(raw_rule)
                        await rule_store.upsert(parsed, max_rules=self._max_rules)
                        self._rules[(parsed.owner, parsed.rule_id)] = parsed
                        migrated_count += 1
                    except (ValidationError, TypeError, ValueError):
                        logger.warning(
                            "Ignoring invalid legacy alert rule %r during migration",
                            rule_id,
                        )
            now = self._clock.now()
            sentinel = CacheEntry(
                key=_MIGRATION_DONE_CACHE_KEY,
                cache_class=CacheClass.DAILY_CHART,
                value={"migrated": migrated_count, "at": now.isoformat()},
                fetched_at=now,
                source="scheduler",
            )
            await self._state.cache.put(sentinel, retain_s=_RULES_RETAIN_S)
            self._migrated_legacy_rules = True
            if migrated_count:
                logger.info(
                    "Migrated %d legacy alert rules into RuleStore", migrated_count
                )
        finally:
            await self._state.locks.release(lease)

    async def aupsert_rule(self, rule: AlertRule) -> AlertRule:
        rule_store = self._rule_store()
        if rule_store is not None:
            await self._ensure_legacy_rules_migrated()
            saved = await rule_store.upsert(rule, max_rules=self._max_rules)
            self._rules[(saved.owner, saved.rule_id)] = saved
            return saved
        return self.upsert_rule(rule)

    async def aremove_rule(self, rule_id: str, *, owner: str = "default") -> bool:
        rule_store = self._rule_store()
        if rule_store is not None:
            await self._ensure_legacy_rules_migrated()
            removed = await rule_store.delete(owner, rule_id)
            self._rules.pop((owner, rule_id), None)
            return removed
        return self.remove_rule(rule_id, owner=owner)

    async def alist_rules(self, *, owner: str | None = None) -> list[AlertRule]:
        rule_store = self._rule_store()
        if rule_store is not None:
            await self._ensure_legacy_rules_migrated()
            for local_rule in list(self._rules.values()):
                if owner is None or local_rule.owner == owner:
                    await rule_store.upsert(local_rule, max_rules=self._max_rules)
            if owner is None:
                persisted = await rule_store.list_all()
                self._rules = {(r.owner, r.rule_id): r for r in persisted}
                return persisted
            persisted_owner = await rule_store.list(owner)
            self._rules = {k: v for k, v in self._rules.items() if k[0] != owner}
            for r in persisted_owner:
                self._rules[(r.owner, r.rule_id)] = r
            return persisted_owner
        return self.list_rules(owner=owner)

    def upsert_digest(self, schedule: DigestSchedule) -> DigestSchedule:
        self._digests[schedule.digest_id] = schedule
        return schedule

    def list_digests(self) -> list[DigestSchedule]:
        return list(self._digests.values())

    # -- cooldown & backoff helpers ---------------------------------------

    def _digest_lease_ttl_s(self) -> int:
        engine_settings = getattr(self._engine, "settings", None)
        overall = getattr(engine_settings, "agent_overall_timeout", 240)
        try:
            overall_int = int(overall)
        except (TypeError, ValueError):
            overall_int = 240
        return max(120, overall_int + 30)

    async def _is_in_cooldown(self, rule: AlertRule, now: AwareDatetime) -> bool:
        now_epoch = now.timestamp()
        rkey = (rule.owner, rule.rule_id)
        mem_last = self._last_fired_epoch.get(rkey)
        if mem_last is not None and (now_epoch - mem_last) < rule.cooldown_s:
            return True
        if self._state is not None:
            entry = await self._state.cache.get(
                f"alert:cooldown:{rule.owner}:{rule.rule_id}"
            )
            if entry is not None and entry.age_s(now) < rule.cooldown_s:
                return True
        return False

    async def _mark_fired(self, rule: AlertRule, now: AwareDatetime) -> None:
        rkey = (rule.owner, rule.rule_id)
        self._last_fired_epoch[rkey] = now.timestamp()
        if self._state is not None:
            entry = CacheEntry(
                key=f"alert:cooldown:{rule.owner}:{rule.rule_id}",
                cache_class=CacheClass.TICKER,
                value={
                    "owner": rule.owner,
                    "rule_id": rule.rule_id,
                    "fired_at": now.isoformat(),
                },
                fetched_at=now,
                source="scheduler",
            )
            await self._state.cache.put(entry, retain_s=rule.cooldown_s)

    async def _get_digest_backoff(
        self, schedule: DigestSchedule, now: AwareDatetime
    ) -> tuple[int, float]:
        now_epoch = now.timestamp()
        mem = self._digest_backoff_state.get(schedule.digest_id)
        if mem is not None:
            failures, next_retry_epoch = mem
            if now_epoch >= next_retry_epoch:
                return failures, 0.0
            return failures, next_retry_epoch

        if self._state is not None:
            entry = await self._state.cache.get(f"digest:backoff:{schedule.digest_id}")
            if entry is not None and isinstance(entry.value, dict):
                raw_failures = entry.value.get("failures", 0)
                raw_next = entry.value.get("next_retry_epoch", 0.0)
                if not isinstance(raw_failures, int | float | str) or isinstance(
                    raw_failures, bool
                ):
                    return 0, 0.0
                if not isinstance(raw_next, int | float | str) or isinstance(
                    raw_next, bool
                ):
                    return 0, 0.0
                try:
                    failures = int(raw_failures)
                    next_retry_epoch = float(raw_next)
                except ValueError:
                    return 0, 0.0
                if now_epoch < next_retry_epoch:
                    self._digest_backoff_state[schedule.digest_id] = (
                        failures,
                        next_retry_epoch,
                    )
                    return failures, next_retry_epoch
                return failures, 0.0
        return 0, 0.0

    async def _record_digest_failure(
        self, schedule: DigestSchedule, now: AwareDatetime
    ) -> float:
        prev_failures, _ = await self._get_digest_backoff(schedule, now)
        failures = prev_failures + 1
        delay_s = min(
            float(schedule.interval_s),
            _BACKOFF_BASE_S * (2 ** (failures - 1)),
        )
        next_retry_epoch = now.timestamp() + delay_s
        self._digest_backoff_state[schedule.digest_id] = (
            failures,
            next_retry_epoch,
        )
        if self._state is not None:
            entry = CacheEntry(
                key=f"digest:backoff:{schedule.digest_id}",
                cache_class=CacheClass.DAILY_CHART,
                value={
                    "digest_id": schedule.digest_id,
                    "failures": failures,
                    "next_retry_epoch": next_retry_epoch,
                },
                fetched_at=now,
                source="scheduler",
            )
            await self._state.cache.put(
                entry, retain_s=max(int(delay_s) + 60, schedule.interval_s)
            )
        return delay_s

    async def _clear_digest_backoff(
        self, schedule: DigestSchedule, now: AwareDatetime
    ) -> None:
        self._digest_backoff_state.pop(schedule.digest_id, None)
        if self._state is not None:
            entry = CacheEntry(
                key=f"digest:backoff:{schedule.digest_id}",
                cache_class=CacheClass.DAILY_CHART,
                value={
                    "digest_id": schedule.digest_id,
                    "failures": 0,
                    "next_retry_epoch": 0.0,
                },
                fetched_at=now,
                source="scheduler",
            )
            await self._state.cache.put(entry, retain_s=0)

    async def _is_digest_due(
        self, schedule: DigestSchedule, now: AwareDatetime
    ) -> bool:
        now_epoch = now.timestamp()
        _, next_retry_epoch = await self._get_digest_backoff(schedule, now)
        if next_retry_epoch > now_epoch:
            return False

        last = self._last_digest_epoch.get(schedule.digest_id)
        if last is not None and (now_epoch - last) < schedule.interval_s:
            return False
        if self._state is not None:
            entry = await self._state.cache.get(f"digest:last:{schedule.digest_id}")
            if entry is not None and entry.age_s(now) < schedule.interval_s:
                self._last_digest_epoch[schedule.digest_id] = (
                    entry.fetched_at.timestamp()
                )
                return False
        return True

    async def _mark_digest_ran(
        self, schedule: DigestSchedule, now: AwareDatetime
    ) -> None:
        self._last_digest_epoch[schedule.digest_id] = now.timestamp()
        await self._clear_digest_backoff(schedule, now)
        if self._state is not None:
            entry = CacheEntry(
                key=f"digest:last:{schedule.digest_id}",
                cache_class=CacheClass.DAILY_CHART,
                value={"digest_id": schedule.digest_id, "ran_at": now.isoformat()},
                fetched_at=now,
                source="scheduler",
            )
            await self._state.cache.put(
                entry, retain_s=max(schedule.interval_s, _DIGEST_RETAIN_S)
            )

    # -- alert & digest execution -----------------------------------------

    async def run_alert_check(
        self, *, chat_id: str | None = None, owner: str | None = None
    ) -> list[AlertEvent]:
        """Evaluate enabled rules (optionally owner-scoped) and deliver alerts."""
        all_rules = await self.alist_rules(owner=owner)
        active_rules = [r for r in all_rules if r.enabled]
        if not active_rules:
            return []

        lease = None
        if self._state is not None:
            lock_name = (
                f"scheduler:alerts:{owner}" if owner is not None else "scheduler:alerts"
            )
            lease = await self._state.locks.acquire(lock_name, ttl_s=30)
            if lease is None:
                logger.debug("Another worker holds %s lease; skipping", lock_name)
                return []

        try:
            now = self._clock.now()
            coin_ids = sorted({r.coin_id for r in active_rules})
            snapshots = await self._market.get_market_snapshots(coin_ids)

            rsi_coins = sorted(
                {
                    r.coin_id
                    for r in active_rules
                    if r.operator in (AlertOperator.RSI_GT, AlertOperator.RSI_LT)
                }
            )
            indicators_by_coin: dict[str, dict[str, Any]] = {}
            for coin_id in rsi_coins:
                try:
                    indicators_by_coin[coin_id] = await async_fetch_snapshot(
                        self._market, coin_id, "daily"
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed fetching daily indicators for %s: %s",
                        coin_id,
                        exc,
                    )

            cv_by_coin: dict[str, CrossValidationReport] = {}
            if self._validator is not None:
                for coin_id in coin_ids:
                    snap = snapshots.get(coin_id)
                    ref_price = (
                        float(snap["current_price"])
                        if snap and snap.get("current_price")
                        else None
                    )
                    if ref_price is not None and ref_price > 0:
                        cv_by_coin[coin_id] = await self._validator.cross_validate(
                            coin_id, reference_price_usd=ref_price
                        )

            triggered_events: list[AlertEvent] = []
            target_chat = chat_id or self._chat_id

            for rule in active_rules:
                if await self._is_in_cooldown(rule, now):
                    continue
                event = evaluate_alert_rule(
                    rule,
                    snapshot=snapshots.get(rule.coin_id),
                    indicator_snapshot=indicators_by_coin.get(rule.coin_id),
                    cross_validation=cv_by_coin.get(rule.coin_id),
                    now=now,
                )
                if event is None:
                    continue

                await self._mark_fired(rule, now)
                triggered_events.append(event)

                receipt: DeliveryReceipt | None = None
                if self._delivery is not None and target_chat:
                    msg = format_alert_message(event)
                    receipt = await self._delivery.send_message(target_chat, msg)

                if self._audit is not None:
                    await asyncio.to_thread(
                        self._audit.record,
                        {
                            "event_type": "alert_triggered",
                            "owner": rule.owner,
                            "rule_id": event.rule_id,
                            "coin_id": event.coin_id,
                            "operator": event.operator.value,
                            "observed_value": event.observed_value,
                            "threshold": event.threshold,
                            "delivered": receipt.delivered if receipt else False,
                        },
                    )

            return triggered_events
        finally:
            if lease is not None and self._state is not None:
                await self._state.locks.release(lease)

    async def run_digest(
        self,
        schedule: DigestSchedule,
        *,
        chat_id: str | None = None,
    ) -> AgentResult | None:
        """Execute a single research digest and deliver it to Telegram."""
        if not schedule.enabled:
            return None

        lease = None
        if self._state is not None:
            lease = await self._state.locks.acquire(
                f"scheduler:digest:{schedule.digest_id}",
                ttl_s=self._digest_lease_ttl_s(),
            )
            if lease is None:
                logger.debug(
                    "Digest %s lock held by another worker; skipping",
                    schedule.digest_id,
                )
                return None

        try:
            now = self._clock.now()
            arun_kwargs: dict[str, Any] = {
                "user_id": f"digest:{schedule.digest_id}",
                "channel": "scheduler",
            }
            if _supports_kwarg(self._engine.arun, "allow_conversational"):
                arun_kwargs["allow_conversational"] = False

            try:
                result: AgentResult = await self._engine.arun(
                    schedule.query, **arun_kwargs
                )
            except Exception as exc:
                delay_s = await self._record_digest_failure(schedule, now)
                logger.warning(
                    "Digest %s failed (%s); backing off for %.0fs",
                    schedule.digest_id,
                    type(exc).__name__,
                    delay_s,
                )
                raise

            await self._mark_digest_ran(schedule, now)

            target_chat = chat_id or self._chat_id
            if self._delivery is not None and target_chat:
                await self._delivery.send_message(
                    target_chat, format_digest_message(result)
                )
            return result
        finally:
            if lease is not None and self._state is not None:
                await self._state.locks.release(lease)

    async def tick_once(self) -> None:
        """Run one scheduler cycle: evaluate alerts + due digests."""
        await self.run_alert_check()
        now = self._clock.now()
        for schedule in list(self._digests.values()):
            if not schedule.enabled:
                continue
            if await self._is_digest_due(schedule, now):
                try:
                    await self.run_digest(schedule)
                except Exception:
                    logger.exception(
                        "Digest %s execution failed during tick",
                        schedule.digest_id,
                    )

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick_once()
            except Exception:
                logger.exception("Error during ResearchScheduler tick")
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self._poll_interval_s
                )
            except TimeoutError:
                continue

    def start(self) -> None:
        """Start background polling loop if not already running."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(
            self._loop(), name="alphamacro-research-scheduler"
        )

    async def stop(self) -> None:
        """Signal background loop to stop and await graceful shutdown."""
        self._stop_event.set()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
