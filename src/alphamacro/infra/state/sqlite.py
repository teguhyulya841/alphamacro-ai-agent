"""SQLite persistent adapters for CacheStore, RateLimiter, LockManager & stores."""

from __future__ import annotations

import asyncio
import builtins
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
from pydantic import ValidationError

from alphamacro.infra.state.memory import (
    MemoryCacheStore,
    MemoryConversationStore,
    MemoryLockManager,
    MemoryRateLimiter,
    MemoryRuleStore,
)
from alphamacro.models import (
    AlertRule,
    CacheClass,
    CacheEntry,
    ChatTurn,
    DegradedMode,
    Lease,
    RateDecision,
    RateRule,
)
from alphamacro.ports import Clock

logger = logging.getLogger(__name__)
_MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_MIGRATION_0001 = _MIGRATIONS_DIR / "0001_init.sql"
_MIGRATION_0002 = _MIGRATIONS_DIR / "0002_conversations.sql"
_MIGRATION_0003 = _MIGRATIONS_DIR / "0003_alert_rules.sql"


class SqliteDatabase:
    """Manages SQLite file initialization, PRAGMAs, and WAL connections."""

    def __init__(self, path: Path, clock: Clock) -> None:
        self.path = path
        self._clock = clock
        self._initialized = False
        self._init_lock = asyncio.Lock()

    def connect(self) -> _SqliteConnectionContext:
        return _SqliteConnectionContext(self.path)

    async def ensure_initialized(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            migrations = (
                (1, _MIGRATION_0001.read_text(encoding="utf-8")),
                (2, _MIGRATION_0002.read_text(encoding="utf-8")),
                (3, _MIGRATION_0003.read_text(encoding="utf-8")),
            )
            now_iso = self._clock.now().isoformat()
            async with self.connect() as db:
                await db.execute("PRAGMA journal_mode=WAL;")
                for version, sql in migrations:
                    await db.executescript(sql)
                    await db.execute(
                        "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                        "VALUES (?, ?)",
                        (version, now_iso),
                    )
                await db.commit()
            self._initialized = True


class _SqliteConnectionContext:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> aiosqlite.Connection:
        self._conn = await aiosqlite.connect(
            self._path,
            timeout=10.0,
            isolation_level=None,
        )
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute("PRAGMA busy_timeout=5000;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None


class SqliteCacheStore:
    """Persistent CacheStore backed by SQLite WAL."""

    def __init__(
        self,
        db: SqliteDatabase,
        clock: Clock,
        *,
        prefix: str = "amc:v1:",
        degraded_mode: DegradedMode = DegradedMode.FAIL_OPEN,
    ) -> None:
        self._db = db
        self._clock = clock
        self._prefix = prefix
        self._degraded = degraded_mode
        self._fallback = MemoryCacheStore(clock, prefix=prefix)

    def _full_key(self, key: str) -> str:
        return key if key.startswith(self._prefix) else f"{self._prefix}{key}"

    async def get(self, key: str) -> CacheEntry | None:
        full_key = self._full_key(key)
        now_epoch = self._clock.now().timestamp()
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                cursor = await conn.execute(
                    "SELECT cache_class, value_json, fetched_at, source, "
                    "schema_version, expires_at_epoch "
                    "FROM kv_cache WHERE key = ?",
                    (full_key,),
                )
                row = await cursor.fetchone()
                if row is None:
                    return None
                (
                    cache_class_raw,
                    value_json,
                    fetched_at_raw,
                    source,
                    schema_version,
                    expires_at_epoch,
                ) = row
                if now_epoch > float(expires_at_epoch):
                    await conn.execute(
                        "DELETE FROM kv_cache WHERE key = ?", (full_key,)
                    )
                    return None
                if int(schema_version) != 1:
                    logger.warning(
                        "Cache schema mismatch for key=%s; treating as miss",
                        full_key,
                    )
                    return None
                return CacheEntry(
                    key=full_key,
                    cache_class=CacheClass(cache_class_raw),
                    value=json.loads(value_json),
                    fetched_at=datetime.fromisoformat(fetched_at_raw),
                    source=source,
                    schema_version=int(schema_version),
                )
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "Corrupt cache entry for key=%s (%s); treating as miss",
                full_key,
                exc,
            )
            return None
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite cache get failed (%s); bypassing persistent cache", exc
            )
            return None

    async def put(self, entry: CacheEntry, *, retain_s: int) -> None:
        full_key = self._full_key(entry.key)
        expires_at_epoch = entry.fetched_at.timestamp() + max(0, retain_s)
        value_json = json.dumps(entry.value, separators=(",", ":"))
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    await conn.execute(
                        "INSERT INTO kv_cache "
                        "(key, cache_class, value_json, fetched_at, source, "
                        "schema_version, expires_at_epoch) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET "
                        "cache_class=excluded.cache_class, "
                        "value_json=excluded.value_json, "
                        "fetched_at=excluded.fetched_at, "
                        "source=excluded.source, "
                        "schema_version=excluded.schema_version, "
                        "expires_at_epoch=excluded.expires_at_epoch",
                        (
                            full_key,
                            entry.cache_class.value,
                            value_json,
                            entry.fetched_at.isoformat(),
                            entry.source,
                            entry.schema_version,
                            expires_at_epoch,
                        ),
                    )
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning("SQLite cache put failed (%s); continuing degraded", exc)


class SqliteRateLimiter:
    """Atomic sliding-window RateLimiter using SQLite BEGIN IMMEDIATE transactions."""

    def __init__(
        self,
        db: SqliteDatabase,
        clock: Clock,
        *,
        prefix: str = "amc:v1:",
        degraded_mode: DegradedMode = DegradedMode.FAIL_OPEN,
    ) -> None:
        self._db = db
        self._clock = clock
        self._prefix = prefix
        self._degraded = degraded_mode
        self._fallback = MemoryRateLimiter(clock, prefix=prefix)

    async def check(self, key: str, rule: RateRule) -> RateDecision:
        now_epoch = self._clock.now().timestamp()
        window_start = now_epoch - rule.window_s
        bucket = f"{self._prefix}rl:{key}"
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    await conn.execute(
                        "DELETE FROM rate_events "
                        "WHERE bucket_key = ? AND ts_epoch <= ?",
                        (bucket, window_start),
                    )
                    cursor = await conn.execute(
                        "SELECT COUNT(*), MIN(ts_epoch) "
                        "FROM rate_events WHERE bucket_key = ?",
                        (bucket,),
                    )
                    row = await cursor.fetchone()
                    count = int(row[0]) if row and row[0] is not None else 0
                    oldest = float(row[1]) if row and row[1] is not None else now_epoch

                    if count >= rule.limit:
                        await conn.execute("COMMIT;")
                        retry_after = max(0.0, rule.window_s - (now_epoch - oldest))
                        return RateDecision(
                            allowed=False,
                            remaining=0,
                            retry_after_s=retry_after,
                        )

                    await conn.execute(
                        "INSERT INTO rate_events (bucket_key, ts_epoch) VALUES (?, ?)",
                        (bucket, now_epoch),
                    )
                    await conn.execute("COMMIT;")
                    remaining = max(0, rule.limit - (count + 1))
                    return RateDecision(
                        allowed=True,
                        remaining=remaining,
                        retry_after_s=0.0,
                    )
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite limiter failed (%s); falling back to memory limiter", exc
            )
            return await self._fallback.check(key, rule)


class SqliteLockManager:
    """Cross-process lease manager backed by SQLite row locks."""

    def __init__(
        self,
        db: SqliteDatabase,
        clock: Clock,
        *,
        prefix: str = "amc:v1:",
        degraded_mode: DegradedMode = DegradedMode.FAIL_OPEN,
    ) -> None:
        self._db = db
        self._clock = clock
        self._prefix = prefix
        self._degraded = degraded_mode
        self._fallback = MemoryLockManager(clock, prefix=prefix)

    async def acquire(self, name: str, ttl_s: int) -> Lease | None:
        now = self._clock.now()
        now_epoch = now.timestamp()
        expires_at = now + timedelta(seconds=ttl_s)
        expires_epoch = expires_at.timestamp()
        full_name = f"{self._prefix}lock:{name}"
        owner = uuid.uuid4().hex
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    await conn.execute(
                        "DELETE FROM leases WHERE name = ? AND expires_at_epoch <= ?",
                        (full_name, now_epoch),
                    )
                    cursor = await conn.execute(
                        "INSERT OR IGNORE INTO leases (name, owner, expires_at_epoch) "
                        "VALUES (?, ?, ?)",
                        (full_name, owner, expires_epoch),
                    )
                    acquired = cursor.rowcount == 1
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
                else:
                    if acquired:
                        return Lease(name=name, owner=owner, expires_at=expires_at)
                    return None
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning("SQLite lock acquire failed (%s); using memory lock", exc)
            return await self._fallback.acquire(name, ttl_s)

    async def release(self, lease: Lease) -> None:
        full_name = f"{self._prefix}lock:{lease.name}"
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    await conn.execute(
                        "DELETE FROM leases WHERE name = ? AND owner = ?",
                        (full_name, lease.owner),
                    )
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite lock release failed (%s); falling back to memory", exc
            )
            await self._fallback.release(lease)


class SqliteConversationStore:
    """Persistent short-term ConversationStore backed by SQLite WAL."""

    def __init__(
        self,
        db: SqliteDatabase,
        clock: Clock,
        *,
        prefix: str = "amc:v1:",
        degraded_mode: DegradedMode = DegradedMode.FAIL_OPEN,
    ) -> None:
        self._db = db
        self._clock = clock
        self._prefix = prefix
        self._degraded = degraded_mode
        self._fallback = MemoryConversationStore(clock, prefix=prefix)

    def _full_key(self, user_key: str) -> str:
        return f"{self._prefix}conv:{user_key}"

    async def append(
        self,
        user_key: str,
        turn: ChatTurn,
        *,
        max_turns: int = 8,
        ttl_s: int = 1800,
    ) -> None:
        full_key = self._full_key(user_key)
        now_epoch = self._clock.now().timestamp()
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    if ttl_s <= 0 or max_turns <= 0:
                        await conn.execute(
                            "DELETE FROM conversation_turns WHERE user_key = ?",
                            (full_key,),
                        )
                        await conn.execute("COMMIT;")
                        return
                    await conn.execute(
                        "DELETE FROM conversation_turns "
                        "WHERE user_key = ? AND expires_at <= ?",
                        (full_key, now_epoch),
                    )
                    expires_at = now_epoch + ttl_s
                    await conn.execute(
                        "INSERT INTO conversation_turns "
                        "(user_key, role, text, created_at, expires_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            full_key,
                            turn.role,
                            turn.text,
                            turn.created_at.timestamp(),
                            expires_at,
                        ),
                    )
                    await conn.execute(
                        "UPDATE conversation_turns SET expires_at = ? "
                        "WHERE user_key = ?",
                        (expires_at, full_key),
                    )
                    await conn.execute(
                        "DELETE FROM conversation_turns "
                        "WHERE user_key = ? AND id NOT IN ("
                        "SELECT id FROM conversation_turns "
                        "WHERE user_key = ? ORDER BY id DESC LIMIT ?"
                        ")",
                        (full_key, full_key, max_turns),
                    )
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite conversation append failed (%s); falling back to memory",
                exc,
            )
            await self._fallback.append(
                user_key, turn, max_turns=max_turns, ttl_s=ttl_s
            )

    async def recent(self, user_key: str, *, limit: int = 8) -> list[ChatTurn]:
        if limit <= 0:
            return []
        full_key = self._full_key(user_key)
        now_epoch = self._clock.now().timestamp()
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                cursor = await conn.execute(
                    "SELECT role, text, created_at FROM conversation_turns "
                    "WHERE user_key = ? AND expires_at > ? "
                    "ORDER BY id DESC LIMIT ?",
                    (full_key, now_epoch, limit),
                )
                rows = list(await cursor.fetchall())
                turns: list[ChatTurn] = []
                for role_raw, text, created_at_epoch in reversed(rows):
                    turns.append(
                        ChatTurn(
                            role=role_raw,
                            text=text,
                            created_at=datetime.fromtimestamp(
                                float(created_at_epoch), tz=UTC
                            ),
                        )
                    )
                return turns
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite conversation recent failed (%s); falling back to memory",
                exc,
            )
            return await self._fallback.recent(user_key, limit=limit)

    async def clear(self, user_key: str) -> None:
        full_key = self._full_key(user_key)
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    await conn.execute(
                        "DELETE FROM conversation_turns WHERE user_key = ?",
                        (full_key,),
                    )
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite conversation clear failed (%s); falling back to memory",
                exc,
            )
            await self._fallback.clear(user_key)


class SqliteRuleStore:
    """Persistent owner-scoped AlertRule store backed by SQLite WAL."""

    def __init__(
        self,
        db: SqliteDatabase,
        clock: Clock,
        *,
        prefix: str = "amc:v1:",
        degraded_mode: DegradedMode = DegradedMode.FAIL_OPEN,
    ) -> None:
        self._db = db
        self._clock = clock
        self._prefix = prefix
        self._degraded = degraded_mode
        self._fallback = MemoryRuleStore(prefix=prefix)

    async def upsert(self, rule: AlertRule, *, max_rules: int = 200) -> AlertRule:
        now_epoch = self._clock.now().timestamp()
        rule_json = rule.model_dump_json()
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    cur = await conn.execute(
                        "SELECT 1 FROM alert_rules WHERE owner = ? AND rule_id = ?",
                        (rule.owner, rule.rule_id),
                    )
                    exists = (await cur.fetchone()) is not None
                    if not exists:
                        cnt_cur = await conn.execute(
                            "SELECT COUNT(*) FROM alert_rules WHERE owner = ?",
                            (rule.owner,),
                        )
                        cnt_row = await cnt_cur.fetchone()
                        count = int(cnt_row[0]) if cnt_row and cnt_row[0] else 0
                        if count >= max_rules:
                            await conn.execute("COMMIT;")
                            raise ValueError(
                                f"Maximum number of alert rules ({max_rules}) "
                                "reached for owner."
                            )
                    await conn.execute(
                        "INSERT INTO alert_rules "
                        "(owner, rule_id, rule_json, updated_at) "
                        "VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(owner, rule_id) DO UPDATE SET "
                        "rule_json=excluded.rule_json, updated_at=excluded.updated_at",
                        (rule.owner, rule.rule_id, rule_json, now_epoch),
                    )
                    await conn.execute("COMMIT;")
                except ValueError:
                    raise
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
                else:
                    return rule
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite rule upsert failed (%s); falling back to memory", exc
            )
            return await self._fallback.upsert(rule, max_rules=max_rules)

    async def delete(self, owner: str, rule_id: str) -> bool:
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                await conn.execute("BEGIN IMMEDIATE;")
                try:
                    cur = await conn.execute(
                        "DELETE FROM alert_rules WHERE owner = ? AND rule_id = ?",
                        (owner, rule_id),
                    )
                    removed = cur.rowcount > 0
                    await conn.execute("COMMIT;")
                except Exception:
                    await conn.execute("ROLLBACK;")
                    raise
                else:
                    return removed
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite rule delete failed (%s); falling back to memory", exc
            )
            return await self._fallback.delete(owner, rule_id)

    async def list(self, owner: str) -> builtins.list[AlertRule]:
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                cur = await conn.execute(
                    "SELECT rule_id, rule_json FROM alert_rules "
                    "WHERE owner = ? ORDER BY updated_at ASC, rule_id ASC",
                    (owner,),
                )
                rows = await cur.fetchall()
                rules: builtins.list[AlertRule] = []
                for rule_id, raw_json in rows:
                    try:
                        rules.append(AlertRule.model_validate_json(raw_json))
                    except (ValidationError, ValueError, TypeError):
                        logger.warning(
                            "Skipping corrupt alert rule %r for owner %r",
                            rule_id,
                            owner,
                        )
                return rules
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning("SQLite rule list failed (%s); falling back to memory", exc)
            return await self._fallback.list(owner)

    async def list_all(self) -> builtins.list[AlertRule]:
        try:
            await self._db.ensure_initialized()
            async with self._db.connect() as conn:
                cur = await conn.execute(
                    "SELECT owner, rule_id, rule_json FROM alert_rules "
                    "ORDER BY updated_at ASC, owner ASC, rule_id ASC"
                )
                rows = await cur.fetchall()
                rules: builtins.list[AlertRule] = []
                for owner, rule_id, raw_json in rows:
                    try:
                        rules.append(AlertRule.model_validate_json(raw_json))
                    except (ValidationError, ValueError, TypeError):
                        logger.warning(
                            "Skipping corrupt alert rule %r for owner %r",
                            rule_id,
                            owner,
                        )
                return rules
        except (aiosqlite.Error, OSError) as exc:
            if self._degraded is DegradedMode.FAIL_CLOSED:
                raise
            logger.warning(
                "SQLite rule list_all failed (%s); falling back to memory", exc
            )
            return await self._fallback.list_all()
