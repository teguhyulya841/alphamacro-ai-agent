"""Tamper-evident audit log (JSON Lines with a SHA-256 hash chain).

Each record embeds the hash of the previous record, so editing or deleting any record
in the middle of the file breaks verification. Truncating the *tail* is only
detectable if the latest hash (printed by ``alphamacro-audit verify``) is anchored
somewhere else (ticket, WORM storage...). By default only a hash of the query is
stored, never its text, and users are pseudonymised.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

GENESIS_HASH = "0" * 64
_TAIL_CHUNK_SIZE = 4096


def _digest(record: Mapping[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    canonical = json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _corrupt_recovery_hint(path: Path) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    backup_name = f"{path.name}.corrupt-{stamp}"
    return (
        f"Do not delete the corrupted file; rename '{path}' to "
        f"'{path.with_name(backup_name)}' manually to start a fresh hash chain."
    )


def _read_tail_state(path: Path) -> tuple[int, str]:
    """Read the last non-empty JSONL record from ``path`` to get (seq, hash)."""
    if not path.exists():
        return 0, GENESIS_HASH

    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size == 0:
            return 0, GENESIS_HASH

        buf = b""
        pos = file_size
        while pos > 0:
            read_len = min(_TAIL_CHUNK_SIZE, pos)
            pos -= read_len
            fh.seek(pos, os.SEEK_SET)
            buf = fh.read(read_len) + buf
            lines = [ln for ln in buf.splitlines() if ln.strip()]
            if len(lines) >= 2 or (pos == 0 and lines):
                last_raw = lines[-1].decode("utf-8")
                record = json.loads(last_raw)
                seq = record.get("seq")
                rec_hash = record.get("hash")
                if not isinstance(seq, int) or not isinstance(rec_hash, str):
                    hint = _corrupt_recovery_hint(path)
                    raise ValueError(f"Malformed tail record in '{path}'. {hint}")

                return seq, rec_hash

    return 0, GENESIS_HASH


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    records: int
    head_hash: str
    error: str | None = None


class AuditLog:
    """Append-only, thread-safe and multi-process-safe audit trail."""

    def __init__(
        self, path: str | Path, *, salt: str, store_query_text: bool = False
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self._path.with_name(f"{self._path.name}.lock")
        self._salt = salt.encode("utf-8")
        self.store_query_text = store_query_text
        self._thread_lock = threading.Lock()
        with self._interprocess_lock():
            result = self.verify(self._path)
            if not result.ok:
                raise ValueError(
                    f"Existing audit log failed verification: {result.error}. "
                    f"{_corrupt_recovery_hint(self._path)}"
                )

    @contextmanager
    def _interprocess_lock(self) -> Iterator[None]:
        """Acquire both an in-process thread lock and an OS file lock."""
        with self._thread_lock, self._lock_path.open("a+b") as lock_fh:
            if sys.platform == "win32":
                lock_fh.seek(0)
                if lock_fh.tell() == 0 and lock_fh.seek(0, os.SEEK_END) == 0:
                    lock_fh.write(b"\0")
                    lock_fh.flush()
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def pseudonymize(self, user_id: int | str) -> str:
        """Stable, non-reversible user reference (HMAC-SHA256 with a secret salt)."""
        return hmac.new(
            self._salt, str(user_id).encode("utf-8"), hashlib.sha256
        ).hexdigest()[:16]

    def record(self, event: Mapping[str, Any]) -> dict[str, Any]:
        with self._interprocess_lock():
            last_seq, prev_hash = _read_tail_state(self._path)
            record: dict[str, Any] = {
                "seq": last_seq + 1,
                "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                **event,
                "prev_hash": prev_hash,
            }
            record["hash"] = _digest(record)
            line = json.dumps(
                record, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return record

    @staticmethod
    def verify(path: str | Path) -> VerifyResult:
        path = Path(path)
        if not path.exists():
            return VerifyResult(True, 0, GENESIS_HASH)
        prev, count = GENESIS_HASH, 0
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return VerifyResult(
                        False, count, prev, f"line {line_no}: invalid JSON"
                    )
                if record.get("seq") != count + 1:
                    return VerifyResult(
                        False, count, prev, f"line {line_no}: sequence gap"
                    )
                if record.get("prev_hash") != prev:
                    return VerifyResult(
                        False, count, prev, f"line {line_no}: chain broken"
                    )
                if record.get("hash") != _digest(record):
                    return VerifyResult(
                        False, count, prev, f"line {line_no}: record modified"
                    )
                prev, count = record["hash"], count + 1
        return VerifyResult(True, count, prev)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="alphamacro-audit", description="Audit log tools."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser(
        "verify", help="Verify the hash chain of an audit log file."
    )
    verify.add_argument("path")
    args = parser.parse_args(argv)

    path = Path(args.path)
    result = AuditLog.verify(path)
    if result.ok:
        print(
            f"OK: {result.records} records. Head hash (anchor this): {result.head_hash}"
        )
        return 0
    print(
        f"FAILED after {result.records} valid records: {result.error}\n"
        f"{_corrupt_recovery_hint(path)}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
