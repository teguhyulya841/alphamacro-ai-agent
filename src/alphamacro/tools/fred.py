"""Federal Reserve Economic Data (FRED) async client and LangChain macro tool."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import AwareDatetime

from alphamacro.clock import SystemClock
from alphamacro.constants import WIB
from alphamacro.exceptions import MarketDataError
from alphamacro.infra.caching import DEFAULT_POLICIES, CachedPayload, CachingFeed
from alphamacro.infra.http import create_async_client, get_json_with_retry
from alphamacro.infra.state.memory import MemoryCacheStore, MemoryLockManager
from alphamacro.models import (
    CacheClass,
    Freshness,
    FreshnessPolicy,
    Observation,
)
from alphamacro.ports import Clock

logger = logging.getLogger(__name__)

FRED_TOOL_NAME = "get_fred_macro_data"
FRED_BASE_URL = "https://api.stlouisfed.org/fred"
FRED_WEB_SERIES_BASE = "https://fred.stlouisfed.org/series"
DEFAULT_FRED_SERIES: tuple[str, ...] = ("CPIAUCSL", "FEDFUNDS", "DGS10")

_SERIES_ID_RE = re.compile(r"^[A-Z0-9_]{1,32}$")
_SHORT_TZ_RE = re.compile(r"([+-]\d{2})$")

FRED_SERIES_INFO: dict[str, dict[str, str]] = {
    "CPIAUCSL": {
        "title": "Consumer Price Index for All Urban Consumers: All Items",
        "units": "Index 1982-1984=100",
        "frequency": "Monthly",
    },
    "FEDFUNDS": {
        "title": "Federal Funds Effective Rate",
        "units": "Percent",
        "frequency": "Monthly",
    },
    "DGS10": {
        "title": (
            "Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity"
        ),
        "units": "Percent",
        "frequency": "Daily",
    },
}

_FRESHNESS_RANK: dict[Freshness, int] = {
    Freshness.FRESH: 0,
    Freshness.STALE: 1,
    Freshness.EXPIRED: 2,
}


@dataclass(frozen=True)
class FredSeriesSnapshot:
    """Latest macro observation paired with official release citation metadata."""

    series_id: str
    title: str
    units: str
    frequency: str
    value: float
    observation_date: str
    release_date: str | None
    release_date_source: str | None
    release_name: str | None
    press_release_url: str | None
    series_url: str
    previous_value: float | None
    previous_date: str | None
    change: float | None
    mom_pct: float | None
    yoy_pct: float | None
    yoy_base_date: str | None
    fetched_at: AwareDatetime
    observed_at: AwareDatetime
    freshness: Freshness
    age_s: float


def normalize_series_id(series_id: str) -> str:
    """Validate and normalise a FRED series ID (prevents URL/query injection)."""
    normalized = (series_id or "").strip().upper()
    if not _SERIES_ID_RE.match(normalized):
        raise MarketDataError(
            f"Series ID FRED '{series_id}' tidak valid. "
            "Gunakan ID resmi seperti CPIAUCSL, FEDFUNDS, atau DGS10."
        )
    return normalized


def _parse_fred_date(raw: Any) -> date | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        return None


def _parse_fred_timestamp(raw: Any, fallback: AwareDatetime) -> AwareDatetime:
    if isinstance(raw, str) and raw.strip():
        cleaned = _SHORT_TZ_RE.sub(r"\1:00", raw.strip().replace("Z", "+00:00"))
        try:
            dt = datetime.fromisoformat(cleaned)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            parsed_date = _parse_fred_date(cleaned)
            if parsed_date is not None:
                return datetime(
                    parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=UTC
                )
    return fallback


def _parse_numeric_observations(
    payload: Any,
) -> list[tuple[str, float, str | None]]:
    """Extract valid numeric ``(date, value, realtime_start)`` rows sorted desc."""
    raw_rows = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(raw_rows, list) or not raw_rows:
        raise MarketDataError("Data observasi seri FRED tidak tersedia.")

    parsed: list[tuple[str, float, str | None]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        date_str = str(row.get("date", "")).strip()
        raw_val = row.get("value")
        if raw_val in (None, "", "."):
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not date_str or not math.isfinite(val):
            continue
        rt_start = row.get("realtime_start")
        rt_clean = str(rt_start).strip() if isinstance(rt_start, str) else None
        parsed.append((date_str, val, rt_clean or None))

    if not parsed:
        raise MarketDataError("Seri FRED tidak memiliki nilai numerik yang valid.")

    parsed.sort(key=lambda item: item[0], reverse=True)
    return parsed


def _find_yoy_base(
    observations: Sequence[tuple[str, float, str | None]],
    latest_date_str: str,
) -> tuple[str, float] | None:
    """Locate an observation from the same month one year prior."""
    latest_date = _parse_fred_date(latest_date_str)
    if latest_date is None:
        return None
    target_year = latest_date.year - 1
    target_month = latest_date.month
    for obs_date_str, obs_val, _ in observations[1:]:
        obs_date = _parse_fred_date(obs_date_str)
        if (
            obs_date is not None
            and obs_date.year == target_year
            and obs_date.month == target_month
        ):
            return obs_date_str, obs_val
    return None


def _worst_freshness(states: Sequence[Freshness]) -> Freshness:
    if not states:
        return Freshness.FRESH
    return max(states, key=lambda item: _FRESHNESS_RANK[item])


class AsyncFredClient:
    """Async FRED API client with CachingFeed support and official release dates."""

    BASE_URL = FRED_BASE_URL

    def __init__(
        self,
        *,
        api_key: str | None = None,
        caching_feed: CachingFeed | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: int = 15,
        cache_ttl: int = 3600,
        clock: Clock | None = None,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) else None
        if self._api_key == "":
            self._api_key = None
        self._timeout = timeout
        self._cache_ttl = cache_ttl
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else create_async_client(
                base_url=self.BASE_URL,
                timeout_s=float(timeout),
            )
        )

        if caching_feed is not None:
            self._feed: CachingFeed | None = caching_feed
        elif cache_ttl > 0:
            policies = dict(DEFAULT_POLICIES)
            if cache_ttl != 3600:
                policies[CacheClass.DAILY_CHART] = FreshnessPolicy(
                    fresh_ttl_s=cache_ttl,
                    stale_ttl_s=max(cache_ttl * 24, 86_400),
                )
            self._feed = CachingFeed(
                MemoryCacheStore(self._clock),
                MemoryLockManager(self._clock),
                self._clock,
                policies=policies,
            )
        else:
            self._feed = None

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def has_api_key(self) -> bool:
        return self._api_key is not None

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise MarketDataError(
                "FRED_API_KEY belum dikonfigurasi. "
                "Gunakan tavily_search sebagai alternatif data makro."
            )
        return self._api_key

    async def _fetch_raw_json(self, path: str, params: dict[str, Any]) -> Any:
        try:
            return await get_json_with_retry(self._client, path, params=params)
        except httpx.TimeoutException as exc:
            raise MarketDataError("FRED timeout. Data makro belum tersedia.") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise MarketDataError(
                    "Autentikasi FRED gagal. Periksa FRED_API_KEY."
                ) from exc
            if status == 404:
                raise MarketDataError(
                    "Data atau seri FRED tidak ditemukan (HTTP 404)."
                ) from exc
            if status == 429:
                raise MarketDataError(
                    "FRED terkena rate limit (HTTP 429). Coba lagi beberapa saat."
                ) from exc
            if status == 400:
                raise MarketDataError(
                    "Permintaan FRED tidak valid (HTTP 400). "
                    "Periksa FRED_API_KEY atau series ID."
                ) from exc
            raise MarketDataError(f"FRED mengembalikan HTTP {status}.") from exc
        except httpx.RequestError as exc:
            raise MarketDataError(
                f"Gagal terhubung ke FRED: {type(exc).__name__}."
            ) from exc
        except ValueError as exc:
            raise MarketDataError("Respons FRED bukan JSON yang valid.") from exc

    async def _get_json(
        self,
        path: str,
        params: dict[str, Any],
        cache_key: str,
    ) -> CachedPayload:
        if self._feed is None:
            payload = await self._fetch_raw_json(path, params)
            return CachedPayload(
                value=payload,
                freshness=Freshness.FRESH,
                fetched_at=self._clock.now(),
                from_cache=False,
            )
        return await self._feed.get_or_fetch(
            key=cache_key,
            cache_class=CacheClass.DAILY_CHART,
            source="fred",
            fetcher=lambda: self._fetch_raw_json(path, params),
        )

    async def _get_optional_json(
        self,
        path: str,
        params: dict[str, Any],
        cache_key: str,
    ) -> CachedPayload | None:
        try:
            return await self._get_json(path, params, cache_key)
        except MarketDataError as exc:
            logger.debug("Optional FRED endpoint %s unavailable: %s", path, exc)
            return None

    async def get_series_snapshot(self, series_id: str) -> FredSeriesSnapshot:
        """Fetch latest observations, series metadata, and official release date."""
        normalized = normalize_series_id(series_id)
        api_key = self._require_api_key()

        obs_params = {
            "series_id": normalized,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 13,
        }
        meta_params = {
            "series_id": normalized,
            "api_key": api_key,
            "file_type": "json",
        }

        obs_cached, series_cached, release_cached = await asyncio.gather(
            self._get_json(
                "/series/observations",
                obs_params,
                f"fred:observations:{normalized}",
            ),
            self._get_optional_json(
                "/series",
                meta_params,
                f"fred:series:{normalized}",
            ),
            self._get_optional_json(
                "/series/release",
                meta_params,
                f"fred:release:{normalized}",
            ),
        )

        observations = _parse_numeric_observations(obs_cached.value)
        latest_date, latest_val, latest_rt = observations[0]
        prev_date, prev_val = (
            (observations[1][0], observations[1][1])
            if len(observations) > 1
            else (None, None)
        )

        series_meta = _extract_first_dict(series_cached, "seriess")
        release_meta = _extract_first_dict(release_cached, "releases")

        release_dates_cached: CachedPayload | None = None
        release_id = release_meta.get("id") if release_meta else None
        if isinstance(release_id, int):
            release_dates_cached = await self._get_optional_json(
                "/release/dates",
                {
                    "release_id": release_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": 1,
                    "include_release_dates_with_no_data": "false",
                },
                f"fred:release_dates:{release_id}",
            )

        release_date, release_date_source = _resolve_release_date(
            release_dates_cached=release_dates_cached,
            series_meta=series_meta,
            realtime_start=latest_rt,
        )

        defaults = FRED_SERIES_INFO.get(normalized, {})
        title = str(
            (series_meta or {}).get("title") or defaults.get("title") or normalized
        )
        units = str((series_meta or {}).get("units") or defaults.get("units") or "")
        frequency = str(
            (series_meta or {}).get("frequency") or defaults.get("frequency") or ""
        )
        release_name = (
            str(release_meta["name"]).strip()
            if release_meta and release_meta.get("name")
            else None
        )
        raw_link = release_meta.get("link") if release_meta else None
        press_release_url = (
            str(raw_link).strip()
            if isinstance(raw_link, str)
            and raw_link.strip().startswith(("http://", "https://"))
            else None
        )

        change = (latest_val - prev_val) if prev_val is not None else None
        is_index = "index" in units.lower() or normalized == "CPIAUCSL"
        mom_pct: float | None = None
        if is_index and prev_val is not None and prev_val != 0:
            mom_pct = ((latest_val - prev_val) / prev_val) * 100.0

        yoy_pct: float | None = None
        yoy_base_date: str | None = None
        if is_index:
            yoy_base = _find_yoy_base(observations, latest_date)
            if yoy_base is not None and yoy_base[1] != 0:
                yoy_base_date = yoy_base[0]
                yoy_pct = ((latest_val - yoy_base[1]) / yoy_base[1]) * 100.0

        payloads = [
            p
            for p in (obs_cached, series_cached, release_cached, release_dates_cached)
            if p is not None
        ]
        now = self._clock.now()
        fetched_at = min(p.fetched_at for p in payloads)
        freshness = _worst_freshness([p.freshness for p in payloads])
        age_s = max(0.0, (now - fetched_at).total_seconds())
        observed_at = _parse_fred_timestamp(
            (series_meta or {}).get("last_updated") or release_date or latest_date,
            fetched_at,
        )

        return FredSeriesSnapshot(
            series_id=normalized,
            title=title,
            units=units,
            frequency=frequency,
            value=latest_val,
            observation_date=latest_date,
            release_date=release_date,
            release_date_source=release_date_source,
            release_name=release_name,
            press_release_url=press_release_url,
            series_url=f"{FRED_WEB_SERIES_BASE}/{normalized}",
            previous_value=prev_val,
            previous_date=prev_date,
            change=change,
            mom_pct=mom_pct,
            yoy_pct=yoy_pct,
            yoy_base_date=yoy_base_date,
            fetched_at=fetched_at,
            observed_at=observed_at,
            freshness=freshness,
            age_s=age_s,
        )

    async def get_core_macro_series(
        self, series_ids: Sequence[str] = DEFAULT_FRED_SERIES
    ) -> list[FredSeriesSnapshot]:
        """Fetch multiple FRED series concurrently."""
        if not series_ids:
            return []
        normalized_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in series_ids:
            norm = normalize_series_id(raw_id)
            if norm not in seen:
                seen.add(norm)
                normalized_ids.append(norm)
        snapshots = await asyncio.gather(
            *(self.get_series_snapshot(sid) for sid in normalized_ids)
        )
        return list(snapshots)

    async def aclose(self) -> None:
        """Close pending background cache refreshes and owned HTTP client."""
        if self._feed is not None:
            await self._feed.aclose()
        if self._owns_client:
            await self._client.aclose()


def _extract_first_dict(
    cached: CachedPayload | None, key: str
) -> dict[str, Any] | None:
    if cached is None or not isinstance(cached.value, dict):
        return None
    items = cached.value.get(key)
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return dict(items[0])
    return None


def _resolve_release_date(
    *,
    release_dates_cached: CachedPayload | None,
    series_meta: dict[str, Any] | None,
    realtime_start: str | None,
) -> tuple[str | None, str | None]:
    release_row = _extract_first_dict(release_dates_cached, "release_dates")
    if release_row is not None:
        parsed = _parse_fred_date(release_row.get("date"))
        if parsed is not None:
            return parsed.isoformat(), "release_dates"

    if series_meta is not None:
        parsed = _parse_fred_date(series_meta.get("last_updated"))
        if parsed is not None:
            return parsed.isoformat(), "series_last_updated"

    parsed = _parse_fred_date(realtime_start)
    if parsed is not None:
        return parsed.isoformat(), "realtime_start"
    return None, None


def _parse_requested_series(series_id: str) -> list[str]:
    cleaned = (series_id or "ALL").strip()
    if not cleaned or cleaned.upper() == "ALL":
        return list(DEFAULT_FRED_SERIES)
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if not parts:
        return list(DEFAULT_FRED_SERIES)
    return [normalize_series_id(part) for part in parts]


def build_fred_observation(snapshots: Sequence[FredSeriesSnapshot]) -> Observation:
    """Build a structured Observation artifact from FRED series snapshots."""
    if not snapshots:
        raise ValueError("snapshots must not be empty")

    metrics: dict[str, float | int | str | None] = {}
    urls: list[str] = []
    seen_urls: set[str] = set()

    def add_url(url: str | None) -> None:
        if url and url not in seen_urls:
            seen_urls.add(url)
            urls.append(url)

    for snap in snapshots:
        metrics[snap.series_id] = snap.value
        metrics[f"{snap.series_id}_observation_date"] = snap.observation_date
        if snap.release_date is not None:
            metrics[f"{snap.series_id}_release_date"] = snap.release_date
        if snap.mom_pct is not None:
            metrics[f"{snap.series_id}_mom_pct"] = round(snap.mom_pct, 4)
        if snap.yoy_pct is not None:
            metrics[f"{snap.series_id}_yoy_pct"] = round(snap.yoy_pct, 4)
        if snap.change is not None:
            metrics[f"{snap.series_id}_change"] = round(snap.change, 4)
        add_url(snap.series_url)
        add_url(snap.press_release_url)

    if len(snapshots) == 1:
        only = snapshots[0]
        metrics["value"] = only.value
        if only.previous_value is not None:
            metrics["previous_value"] = only.previous_value
        if only.yoy_pct is not None:
            metrics["yoy_pct"] = round(only.yoy_pct, 4)
        if only.mom_pct is not None:
            metrics["mom_pct"] = round(only.mom_pct, 4)

    return Observation(
        source="fred",
        endpoint="/series/observations",
        entity=",".join(snap.series_id for snap in snapshots),
        observed_at=max(snap.observed_at for snap in snapshots),
        fetched_at=min(snap.fetched_at for snap in snapshots),
        freshness=_worst_freshness([snap.freshness for snap in snapshots]),
        age_s=max(snap.age_s for snap in snapshots),
        metrics=metrics,
        urls=urls,
    )


def format_fred_snapshots(
    snapshots: Sequence[FredSeriesSnapshot], retrieved_at: str
) -> str:
    """Render FRED series snapshots with official release dates for citations."""
    lines = [
        "FEDERAL RESERVE MACRO DATA (FRED)",
        f"Retrieved At: {retrieved_at}",
        "Source: Federal Reserve Bank of St. Louis (FRED API)",
    ]
    for snap in snapshots:
        unit_suffix = "%" if "percent" in snap.units.lower() else ""
        lines.extend(
            [
                "",
                f"Series: {snap.series_id} — {snap.title}",
                f"Value: {snap.value:.3f}{unit_suffix} ({snap.units})",
            ]
        )
        delta_parts: list[str] = []
        if snap.mom_pct is not None:
            delta_parts.append(f"MoM Change: {snap.mom_pct:+.2f}%")
        if snap.yoy_pct is not None and snap.yoy_base_date is not None:
            delta_parts.append(
                f"YoY Change: {snap.yoy_pct:+.2f}% (vs {snap.yoy_base_date})"
            )
        if not delta_parts and snap.change is not None and snap.previous_date:
            suffix = " pp" if unit_suffix == "%" else ""
            delta_parts.append(
                f"Change vs Prior ({snap.previous_date}): {snap.change:+.3f}{suffix}"
            )
        if delta_parts:
            lines.append(" | ".join(delta_parts))
        lines.append(
            f"Observation Date: {snap.observation_date} | Frequency: {snap.frequency}"
        )
        release_label = snap.release_date or "Tidak tersedia"
        if snap.release_name:
            release_label = f"{release_label} (Release: {snap.release_name})"
        lines.append(f"Official Release Date: {release_label}")
        lines.append(f"Source URL: {snap.series_url}")
        if snap.press_release_url:
            lines.append(f"Press Release: {snap.press_release_url}")

    return "\n".join(lines)


def build_async_macro_data_tool(client: AsyncFredClient):
    """Wrap an :class:`AsyncFredClient` as an async tool emitting Observation."""

    @tool(FRED_TOOL_NAME, response_format="content_and_artifact")
    async def get_fred_macro_data(
        series_id: str = "ALL",
    ) -> tuple[str, Observation | None]:
        """Fetch official Federal Reserve macro series (CPIAUCSL, FEDFUNDS, DGS10)
        from FRED along with their official release dates for verified citations.

        Args:
            series_id: FRED series ID ('CPIAUCSL', 'FEDFUNDS', 'DGS10'),
                comma-separated IDs, or 'ALL' (default) to fetch all three.
        """
        try:
            requested = _parse_requested_series(series_id)
            snapshots = await client.get_core_macro_series(requested)
            fetched_at = min(snap.fetched_at for snap in snapshots)
            retrieved = fetched_at.astimezone(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
            obs = build_fred_observation(snapshots)
            return format_fred_snapshots(snapshots, retrieved), obs
        except MarketDataError as exc:
            logger.warning("FRED macro data tool failed: %s", exc)
            return f"TOOL ERROR: {exc}", None
        except Exception:  # tools must never crash the agent loop
            logger.exception("Unexpected error in FRED macro data tool")
            return (
                "TOOL ERROR: kesalahan internal saat mengambil data makro FRED.",
                None,
            )

    return get_fred_macro_data
