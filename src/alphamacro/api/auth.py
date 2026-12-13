"""API-key utilities with optional scope and expiration metadata.

Keys are shown once at creation; only SHA-256 hashes and metadata are stored.
Supported configuration entry format: ``name:sha256hex[:scope][:expiry]``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

KEY_PREFIX: Final = "amc_"
KEY_HASH_RE: Final = re.compile(r"^[0-9a-f]{64}$")
VALID_SCOPES: Final[frozenset[str]] = frozenset({"read", "write", "admin"})
DEFAULT_SCOPES: Final[frozenset[str]] = frozenset({"read", "write", "admin"})


@dataclass(frozen=True)
class ApiKeyRecord:
    """Parsed API key hash entry with optional access scopes and UTC expiry."""

    name: str
    digest: str
    scopes: frozenset[str] = DEFAULT_SCOPES
    expires_at: datetime | None = None

    def allows(self, required_scope: str) -> bool:
        """Return True if this key grants ``required_scope``."""
        if "admin" in self.scopes:
            return True
        if required_scope == "read" and "write" in self.scopes:
            return True
        return required_scope in self.scopes

    def is_expired(self, now: datetime | None = None) -> bool:
        """Return True if ``expires_at`` is set and strictly in the past."""
        if self.expires_at is None:
            return False
        current = now if now is not None else datetime.now(UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        return current > self.expires_at


def parse_scopes(raw: str) -> frozenset[str]:
    """Parse ``read``, ``write``, ``admin``, or ``+``-joined scope tokens."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return DEFAULT_SCOPES
    tokens = frozenset(part.strip() for part in cleaned.split("+") if part.strip())
    if not tokens or not tokens.issubset(VALID_SCOPES):
        allowed = ", ".join(sorted(VALID_SCOPES))
        raise ValueError(f"Invalid API key scope {raw!r}; expected one of: {allowed}.")
    return tokens


def parse_expiry(raw: str) -> datetime:
    """Parse ISO-8601 date (``YYYY-MM-DD``) or timestamp into an aware UTC datetime."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("API key expiry must not be empty.")
    if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
        parsed_date = datetime.fromisoformat(cleaned)
        return parsed_date.replace(
            hour=23, minute=59, second=59, microsecond=999999, tzinfo=UTC
        )
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _looks_like_expiry(value: str) -> bool:
    try:
        parse_expiry(value)
    except ValueError:
        return False
    return True


def parse_api_key_entry(item: str) -> ApiKeyRecord:
    """Parse a single ``name:hash[:scope][:expiry]`` entry."""
    parts = [part.strip() for part in item.split(":", 3)]
    if len(parts) < 2:
        raise ValueError(
            "API_KEY_HASHES entries must look like 'name:sha256hex[:scope][:expiry]'."
        )
    name, digest = parts[0], parts[1].lower()
    if not name or not KEY_HASH_RE.match(digest):
        raise ValueError(
            "API_KEY_HASHES entries must look like 'name:sha256hex[:scope][:expiry]'."
        )

    scopes = DEFAULT_SCOPES
    expires_at: datetime | None = None

    if len(parts) == 3:
        third = parts[2]
        if third:
            if _looks_like_expiry(third):
                expires_at = parse_expiry(third)
            else:
                scopes = parse_scopes(third)
    elif len(parts) == 4:
        third, fourth = parts[2], parts[3]
        if third:
            scopes = parse_scopes(third)
        if fourth:
            expires_at = parse_expiry(fourth)

    return ApiKeyRecord(
        name=name,
        digest=digest,
        scopes=scopes,
        expires_at=expires_at,
    )


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def generate_key() -> tuple[str, str]:
    """Return ``(plaintext_key, sha256_hash)``. Store only the hash."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    return key, hash_key(key)


def authenticate_key(
    provided: str | None,
    keys: Mapping[str, str | ApiKeyRecord],
    *,
    now: datetime | None = None,
) -> ApiKeyRecord | None:
    """Return matching ``ApiKeyRecord`` if valid and active (constant-time)."""
    if not provided:
        return None
    digest = hash_key(provided)
    matched: ApiKeyRecord | None = None
    for name, entry in keys.items():
        if isinstance(entry, ApiKeyRecord):
            record = entry
        else:
            record = ApiKeyRecord(name=name, digest=entry)
        # No early exit so comparison timing does not reveal which key matched.
        if hmac.compare_digest(digest, record.digest):
            matched = record
    if matched is None or matched.is_expired(now=now):
        return None
    return matched


def verify_key(
    provided: str | None,
    hashes: Mapping[str, str | ApiKeyRecord],
    *,
    now: datetime | None = None,
) -> str | None:
    """Return the key *name* if ``provided`` matches an active stored hash."""
    record = authenticate_key(provided, hashes, now=now)
    return record.name if record is not None else None


def keygen_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="alphamacro-keygen", description="Create an API key."
    )
    parser.add_argument("name", help="Label for the key owner, e.g. 'acme-research'.")
    parser.add_argument(
        "--scope",
        default=None,
        help="Optional access scope: read, write, admin, or read+write.",
    )
    parser.add_argument(
        "--expires",
        default=None,
        help="Optional UTC expiration date/timestamp (e.g. 2027-12-31).",
    )
    args = parser.parse_args(argv)
    if ":" in args.name or "," in args.name:
        parser.error("name must not contain ':' or ','")

    scope_suffix = ""
    if args.scope:
        try:
            parsed_scopes = parse_scopes(args.scope)
        except ValueError as exc:
            parser.error(str(exc))
        scope_suffix = "+".join(sorted(parsed_scopes))

    expiry_suffix = ""
    if args.expires:
        try:
            parsed_exp = parse_expiry(args.expires)
        except ValueError as exc:
            parser.error(str(exc))
        expiry_suffix = parsed_exp.isoformat()

    key, digest = generate_key()
    env_entry = f"{args.name}:{digest}"
    if scope_suffix or expiry_suffix:
        env_entry += f":{scope_suffix}"
    if expiry_suffix:
        env_entry += f":{expiry_suffix}"

    print("API key (shown ONCE, give it to the client, never commit it):")
    print(f"  {key}\n")
    print("Add this to the server environment (.env):")
    print(f"  API_KEY_HASHES={env_entry}")
    print("(append with a comma to keep existing keys)")
    return 0
