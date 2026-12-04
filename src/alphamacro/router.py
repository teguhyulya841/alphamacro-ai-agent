"""Intent router with two-layer conversational detection, retry, and safe fallback."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from alphamacro.constants import DEFAULT_CATEGORY
from alphamacro.infra.http import is_transient_error
from alphamacro.models import RouteQuery
from alphamacro.prompts import ROUTER_PROMPT

logger = logging.getLogger(__name__)

# (keywords, category name). Example rule; use a category that is valid in
# your RouteQuery model:
#   (("harga", "price", "berapa harga"), "MARKET_DATA"),
KeywordRule = tuple[tuple[str, ...], str]

_MAX_FAST_GREETING_CHARS = 60

_ASSET_OR_TICKER_RE = re.compile(
    r"\b("
    r"btc|bitcoin|eth|ethereum|sol|solana|bnb|xrp|ripple|ada|cardano|doge|"
    r"avax|dot|link|matic|pol|ton|sui|apt|arb|op|pepe|shib|ltc|bch|atom|"
    r"near|uni|aave|tia|inj|sei|fet|rndr|wld|ondo|kas|trx|xlm|hbar|icp|"
    r"fil|etc|vet|algo|ftm|sand|mana|axs|gala|ape|crv|ldo|mkr|snx|comp|"
    r"jup|pyth|wif|bonk|floki|usdt|usdc|dai|altcoin"
    r")\b",
    re.IGNORECASE,
)

_RESEARCH_SIGNAL_RE = re.compile(
    r"\b("
    r"harga|price|chart|grafik|market\s*cap|volume|etf|funding|open\s*interest|"
    r"likuidasi|liquidation|dominance|pump|dump|bullish|bearish|outlook|"
    r"prediksi|target|sinyal|signal|analisa|analisis|analyze|analysis|"
    r"cek|check|update|berita|news|terbaru|terkini|sekarang|hari\s*ini|"
    r"saat\s*ini|minggu\s*ini|bulan\s*ini|today|now|latest|current|breaking|"
    r"fed|fomc|powell|cpi|pce|inflasi|inflation|suku\s*bunga|interest\s*rate|"
    r"dxy|treasury|yield|resesi|recession|gdp|nfp|likuiditas|liquidity|"
    r"rsi|macd|sma|ema|bollinger|atr|support|resistance|candlestick|"
    r"breakout|divergence|overbought|oversold|portofolio|portfolio"
    r")\b",
    re.IGNORECASE,
)

_CONVERSATIONAL_HEURISTIC_RE = re.compile(
    r"^(?:"
    r"halo|hai|hi|hello|hey|yo|p|tes|test|permisi|"
    r"(?:selamat\s+)?(?:pagi|siang|sore|malam)|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"assalamualaikum|apa\s+kabar|how\s+are\s+you|"
    r"(?:terima\s+kasih|makasih|thanks|thank\s+you|thx)(?:\s+(?:banyak|ya|min|bot))?|"
    r"ok(?:e)?|siap|sip|mantap|bagus|noted|paham|mengerti|bye|dadah|"
    r"(?:kamu\s+siapa|siapa\s+kamu|who\s+are\s+you)|"
    r"(?:kamu\s+)?bisa\s+(?:apa(?:\s+saja)?|bantu\s+apa(?:\s+saja)?)|"
    r"what\s+can\s+you\s+do|fitur\s+kamu|cara\s+pakai|bantuan|help"
    r")[\s!?.~,]*$",
    re.IGNORECASE,
)


def has_research_signal(query: str) -> bool:
    """Return True when query mentions assets, prices, macro/tech terms, or recency."""
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return False
    return bool(
        _ASSET_OR_TICKER_RE.search(cleaned) or _RESEARCH_SIGNAL_RE.search(cleaned)
    )


def detect_conversational(query: str) -> bool:
    """Layer-1 heuristic: fast, zero-LLM match for short greetings/capabilities."""
    cleaned = " ".join(query.strip().split())
    if not cleaned or len(cleaned) > _MAX_FAST_GREETING_CHARS:
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False
    if has_research_signal(cleaned):
        return False
    return bool(_CONVERSATIONAL_HEURISTIC_RE.match(cleaned))


class IntentRouter:
    """Classify a query into a research category; never raises.

    Order: Layer-1 conversational heuristic -> LLM (with retry on transient
    errors) -> Layer-1 heuristic fallback -> keyword heuristic ->
    ``DEFAULT_CATEGORY``.
    """

    def __init__(
        self,
        structured_llm: Any,
        *,
        retries: int = 1,
        retry_delay: float = 1.0,
        keyword_rules: Sequence[KeywordRule] | None = None,
    ) -> None:
        self._llm = structured_llm
        self._retries = max(0, retries)
        self._retry_delay = retry_delay
        self._keyword_rules = tuple(keyword_rules or ())

    def classify(self, query: str) -> RouteQuery:
        if detect_conversational(query):
            return RouteQuery(
                category="CONVERSATIONAL",
                reasoning="Heuristik lapisan 1: sapaan atau pertanyaan kapabilitas.",
            )

        started = time.perf_counter()
        last_exc: Exception | None = None
        messages = [("system", ROUTER_PROMPT), ("human", query)]

        for attempt in range(self._retries + 1):
            try:
                result = self._llm.invoke(messages)
                if not isinstance(result, RouteQuery):
                    raise TypeError(
                        f"Router output has wrong type: {type(result).__name__}"
                    )
                logger.info(
                    "Router -> %s (%.2fs)",
                    result.category,
                    time.perf_counter() - started,
                )
                return result  # noqa: TRY300
            except Exception as exc:
                last_exc = exc
                if attempt < self._retries and is_transient_error(exc):
                    logger.info(
                        "Router transient error (%s); retry %d/%d",
                        type(exc).__name__,
                        attempt + 1,
                        self._retries,
                    )
                    time.sleep(self._retry_delay)
                    continue
                break

        return self._fallback_route(query, last_exc)

    async def aclassify(self, query: str) -> RouteQuery:
        """Async intent classification using ``ainvoke`` and non-blocking backoff."""
        if detect_conversational(query):
            return RouteQuery(
                category="CONVERSATIONAL",
                reasoning="Heuristik lapisan 1: sapaan atau pertanyaan kapabilitas.",
            )

        started = time.perf_counter()
        last_exc: Exception | None = None
        messages = [("system", ROUTER_PROMPT), ("human", query)]
        ainvoke = getattr(self._llm, "ainvoke", None)

        for attempt in range(self._retries + 1):
            try:
                if inspect.iscoroutinefunction(ainvoke):
                    result = await ainvoke(messages)
                else:
                    result = await asyncio.to_thread(self._llm.invoke, messages)
                if not isinstance(result, RouteQuery):
                    raise TypeError(
                        f"Router output has wrong type: {type(result).__name__}"
                    )
                logger.info(
                    "Router -> %s (%.2fs)",
                    result.category,
                    time.perf_counter() - started,
                )
                return result  # noqa: TRY300
            except Exception as exc:
                last_exc = exc
                if attempt < self._retries and is_transient_error(exc):
                    logger.info(
                        "Router transient error (%s); retry %d/%d",
                        type(exc).__name__,
                        attempt + 1,
                        self._retries,
                    )
                    await asyncio.sleep(self._retry_delay)
                    continue
                break

        return self._fallback_route(query, last_exc)

    def _fallback_route(self, query: str, last_exc: Exception | None) -> RouteQuery:
        if detect_conversational(query):
            return RouteQuery(
                category="CONVERSATIONAL",
                reasoning="Fallback heuristik lapisan 1: pesan percakapan ringan.",
            )

        heuristic = self._keyword_route(query)
        if heuristic is not None:
            logger.warning(
                "Router failed (%s: %s); using keyword fallback -> %s",
                type(last_exc).__name__,
                last_exc,
                heuristic.category,
            )
            return heuristic

        logger.warning(
            "Router failed (%s: %s); falling back to %s",
            type(last_exc).__name__,
            last_exc,
            DEFAULT_CATEGORY,
        )
        return RouteQuery(
            category=DEFAULT_CATEGORY,  # type: ignore[arg-type]
            reasoning=(
                "Fallback otomatis: router tidak dapat mengklasifikasikan pertanyaan."
            ),
        )

    def _keyword_route(self, query: str) -> RouteQuery | None:
        lowered = query.lower()
        for keywords, category in self._keyword_rules:
            if any(kw.lower() in lowered for kw in keywords):
                try:
                    return RouteQuery(
                        category=category,  # type: ignore[arg-type]
                        reasoning=(
                            "Fallback heuristik kata kunci: router LLM tidak tersedia."
                        ),
                    )
                except Exception:  # invalid category -> fall through to the default
                    logger.debug("Invalid keyword rule category %r", category)
        return None
