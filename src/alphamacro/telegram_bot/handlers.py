"""Telegram message handling, kept separate from wiring so it is unit-testable."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import inspect
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from typing import Any, TypeVar

import requests
from telebot.apihelper import ApiTelegramException
from telebot.types import LinkPreviewOptions

from alphamacro import __version__
from alphamacro.clock import SystemClock
from alphamacro.compliance import scan_input
from alphamacro.config import BotSettings
from alphamacro.exceptions import InvalidQueryError
from alphamacro.infra.state.memory import MemoryRateLimiter
from alphamacro.models import ChatTurn, RateRule, RouteQuery
from alphamacro.ports import RateLimiter
from alphamacro.telegram_bot.formatting import (
    render_and_split_telegram_html,
    render_trust_badge,
)
from alphamacro.telegram_bot.throttle import (
    ActiveUserRegistry,
    SlidingWindowRateLimiter,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
_TRANSIENT_NETWORK_ERRORS = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)
_MAX_USER_TURN_CHARS = 500
_MAX_ASSISTANT_TURN_CHARS = 300
_DAILY_QUOTA_WINDOW_S = 86_400


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _summarize_assistant_turn(
    report: str, max_chars: int = _MAX_ASSISTANT_TURN_CHARS
) -> str:
    """Create a compact plain-text summary of the assistant reply for memory."""
    text = re.sub(r"```[\s\S]*?```", " ", report)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


WELCOME_HTML = (
    "\U0001f916 <b>AlphaMacro-Crypto Agent</b>\n"
    "<i>Alpha Intelligence Mentor</i> aktif.\n\n"
    "Kirim topik makro atau aset kripto yang ingin dianalisis.\n"
    "Contoh: <code>Analisa BTC dan DXY hari ini</code>\n\n"
    "Perintah: /help, /reset, /about\n\n"
    "\u26a0\ufe0f <i>Informasi edukatif, bukan nasihat investasi.</i>"
)

ABOUT_HTML = (
    f"<b>AlphaMacro-Crypto</b> v{__version__}\n"
    "Riset makroekonomi &amp; kripto berbasis AI "
    "(router + agent + data CoinGecko &amp; web).\n\n"
    "<b>Privasi &amp; Memori:</b> bot menyimpan konteks percakapan singkat yang telah "
    "diredaksi (maksimal 8 giliran) untuk memahami pertanyaan lanjutan. Riwayat ini "
    "kedaluwarsa otomatis dalam 30 menit dan dapat dihapus kapan saja melalui "
    "/reset. Pesan juga diteruskan ke penyedia AI dan pencarian web (Tavily) untuk "
    "menghasilkan jawaban.\n\n"
    "<b>Disclaimer:</b> Laporan dihasilkan AI, dapat mengandung kesalahan, dan bukan "
    "nasihat investasi. Aset kripto berisiko tinggi."
)

UNSUPPORTED_CONTENT_TYPES = [
    "photo", "document", "voice", "video", "audio", "sticker",
    "location", "contact", "video_note", "animation",
]  # fmt: skip


class TypingIndicator:
    """Keep Telegram's 'typing...' status alive during long-running work."""

    def __init__(self, bot: Any, chat_id: int, interval: float = 4.0) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _send(self) -> None:
        try:
            self._bot.send_chat_action(self._chat_id, "typing")
        except Exception:
            logger.debug("send_chat_action failed", exc_info=True)

    def _run(self) -> None:
        self._send()
        while not self._stop.wait(self._interval):
            self._send()

    def __enter__(self) -> TypingIndicator:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


class BotController:
    """Business logic for the bot: auth, throttling, execution, safe error reporting."""

    def __init__(
        self,
        bot: Any,
        engine: Any,
        settings: BotSettings,
        *,
        max_query_chars: int,
        limiter: SlidingWindowRateLimiter | None = None,
        daily_limiter: RateLimiter | None = None,
        active_users: ActiveUserRegistry | None = None,
        sleep: Callable[[float], None] = time.sleep,
        retry_delays: tuple[float, ...] = (2.0, 5.0),
    ) -> None:
        self._bot = bot
        self._engine = engine
        self._settings = settings
        self._max_query_chars = max_query_chars
        self._limiter = limiter or SlidingWindowRateLimiter(
            settings.rate_limit_per_minute
        )
        self._daily_limiter: RateLimiter | None = daily_limiter
        self._fallback_daily_limiter: RateLimiter | None = None
        self._active = active_users or ActiveUserRegistry()
        self._jobs = threading.BoundedSemaphore(settings.max_concurrent_jobs)
        self._sleep = sleep
        self._retry_delays = retry_delays
        if not settings.allowed_user_ids:
            if settings.allow_public:
                logger.warning(
                    "BOT_ALLOW_PUBLIC=true with empty TELEGRAM_ALLOWED_USER_IDS; "
                    "public bot access is active (daily_quota=%d)",
                    settings.daily_quota,
                )
            else:
                logger.warning(
                    "BOT_ALLOW_PUBLIC=false with empty TELEGRAM_ALLOWED_USER_IDS; "
                    "fail-closed mode active, all non-info requests will be rejected"
                )

    # -- registration -----------------------------------------------------

    def register(self) -> None:
        bot = self._bot
        bot.message_handler(commands=["start", "help"])(self.on_start)
        bot.message_handler(commands=["about"])(self.on_about)
        bot.message_handler(commands=["reset"])(self.on_reset)
        bot.message_handler(
            content_types=["text"], func=lambda m: (m.text or "").startswith("/")
        )(self.on_unknown_command)
        bot.message_handler(content_types=["text"])(self.on_text)
        bot.message_handler(content_types=UNSUPPORTED_CONTENT_TYPES)(
            self.on_unsupported
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _user_id(message: Any) -> int:
        user = getattr(message, "from_user", None)
        return int(user.id) if user else int(message.chat.id)

    @staticmethod
    def _is_private(message: Any) -> bool:
        return getattr(message.chat, "type", "private") == "private"

    def _is_authorized(self, user_id: int) -> bool:
        allowed = self._settings.allowed_user_ids
        if allowed:
            return user_id in allowed
        return self._settings.allow_public

    def _get_daily_limiter(self) -> RateLimiter | None:
        if self._settings.daily_quota <= 0:
            return None
        if self._daily_limiter is not None:
            return self._daily_limiter
        state = getattr(self._engine, "state", None)
        state_limiter = getattr(state, "limiter", None) if state is not None else None
        if state_limiter is not None:
            return state_limiter
        if self._fallback_daily_limiter is None:
            self._fallback_daily_limiter = MemoryRateLimiter(SystemClock())
        return self._fallback_daily_limiter

    def _enforce_daily_quota(self, chat_id: int, user_id: int) -> bool:
        limiter = self._get_daily_limiter()
        if limiter is None:
            return True
        rule = RateRule(
            limit=self._settings.daily_quota,
            window_s=_DAILY_QUOTA_WINDOW_S,
        )
        try:
            decision = self._run_coro(limiter.check(f"bot:daily:{user_id}", rule))
        except Exception:
            logger.warning(
                "Daily quota check failed for user_id=%s; failing closed",
                user_id,
                exc_info=True,
            )
            self._send_html(
                chat_id,
                "\u26a0\ufe0f Layanan sedang sibuk. Silakan coba lagi nanti.",
            )
            return False
        if not decision.allowed:
            logger.warning(
                "Daily quota exceeded user_id=%s limit=%d",
                user_id,
                self._settings.daily_quota,
            )
            self._send_html(
                chat_id,
                "\u26a0\ufe0f Kuota harian Anda telah habis "
                f"(maksimal {self._settings.daily_quota} permintaan per 24 jam). "
                "Silakan coba lagi nanti.",
            )
            return False
        return True

    def _pseudonymize_user(self, user_id: int) -> str:
        """Derive a stable HMAC user key (matching AuditLog.pseudonymize)."""
        audit = getattr(self._engine, "audit", None)
        if audit is not None and callable(getattr(audit, "pseudonymize", None)):
            return str(audit.pseudonymize(user_id))
        secret = self._settings.telegram_token.get_secret_value().encode("utf-8")
        return hmac.new(secret, f"tg:{user_id}".encode(), hashlib.sha256).hexdigest()[
            :16
        ]

    def _get_conversation_store(self) -> Any | None:
        if not self._settings.conversation_enabled:
            return None
        state = getattr(self._engine, "state", None)
        return getattr(state, "conversations", None) if state is not None else None

    def _run_coro(self, coro: Coroutine[Any, Any, _T]) -> _T:
        get_loop = getattr(self._engine, "_get_loop_thread", None)
        if callable(get_loop):
            return get_loop().run(coro, timeout=5.0)
        return asyncio.run(coro)

    def _load_history(self, user_key: str) -> list[ChatTurn]:
        store = self._get_conversation_store()
        if store is None:
            return []
        try:
            return self._run_coro(
                store.recent(user_key, limit=self._settings.conversation_max_turns)
            )
        except Exception:
            logger.debug("Failed to load conversation history", exc_info=True)
            return []

    def _save_turns(self, user_key: str, raw_query: str, report: str) -> None:
        store = self._get_conversation_store()
        if store is None:
            return
        try:
            redacted_query = scan_input(raw_query).redacted_query.strip()
            user_text = redacted_query[:_MAX_USER_TURN_CHARS]
            assistant_text = _summarize_assistant_turn(report)
            ttl_s = self._settings.conversation_ttl_s
            max_turns = self._settings.conversation_max_turns
            now = datetime.now(UTC)

            async def _append_pair() -> None:
                if user_text:
                    await store.append(
                        user_key,
                        ChatTurn(role="user", text=user_text, created_at=now),
                        ttl_s=ttl_s,
                        max_turns=max_turns,
                    )
                if assistant_text:
                    await store.append(
                        user_key,
                        ChatTurn(role="assistant", text=assistant_text, created_at=now),
                        ttl_s=ttl_s,
                        max_turns=max_turns,
                    )

            self._run_coro(_append_pair())
        except Exception:
            logger.debug("Failed to save conversation turns", exc_info=True)

    def _with_retry(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Retry transient network failures talking to Telegram (resets, timeouts)."""
        for attempt, delay in enumerate((*self._retry_delays, None)):
            try:
                return func(*args, **kwargs)
            except _TRANSIENT_NETWORK_ERRORS as exc:
                if delay is None:
                    raise
                logger.warning(
                    "Telegram network error (%s); retry %d/%d in %.0fs",
                    type(exc).__name__,
                    attempt + 1,
                    len(self._retry_delays),
                    delay,
                )
                self._sleep(delay)

    def _send_html(self, chat_id: int, text: str) -> None:
        self._with_retry(
            self._bot.send_message,
            chat_id,
            text,
            parse_mode="HTML",
            link_preview_options=_NO_PREVIEW,
        )

    def _send_formatted_chunk(
        self, chat_id: int, markdown_chunk: str, html_chunk: str
    ) -> None:
        """Send pre-rendered HTML; if Telegram rejects markup, resend plain text."""
        try:
            self._send_html(chat_id, html_chunk)
        except ApiTelegramException as exc:
            if exc.error_code != 400:
                raise
            logger.warning(
                "Telegram rejected HTML (%s); sending plain text", exc.description
            )
            self._with_retry(
                self._bot.send_message,
                chat_id,
                markdown_chunk,
                link_preview_options=_NO_PREVIEW,
            )

    def _safe_delete(self, chat_id: int, message_id: int | None) -> None:
        if message_id is None:
            return
        try:
            self._bot.delete_message(chat_id, message_id)
        except Exception:
            logger.debug("delete_message failed", exc_info=True)

    # -- handlers ---------------------------------------------------------

    def on_start(self, message: Any) -> None:
        if self._is_private(message):
            self._send_html(message.chat.id, WELCOME_HTML)

    def on_about(self, message: Any) -> None:
        if self._is_private(message):
            self._send_html(message.chat.id, ABOUT_HTML)

    def on_reset(self, message: Any) -> None:
        if not self._is_private(message):
            return
        chat_id = message.chat.id
        user_id = self._user_id(message)
        if not self._is_authorized(user_id):
            self._send_html(chat_id, "\u26d4 Anda tidak memiliki akses ke bot ini.")
            return
        state = getattr(self._engine, "state", None)
        store = getattr(state, "conversations", None) if state is not None else None
        if store is not None:
            try:
                user_key = self._pseudonymize_user(user_id)
                self._run_coro(store.clear(user_key))
            except Exception:
                logger.debug("Failed to clear conversation history", exc_info=True)
        self._send_html(
            chat_id,
            "\U0001f9f9 Riwayat percakapan Anda telah dihapus. "
            "Silakan mulai topik baru.",
        )

    def on_unknown_command(self, message: Any) -> None:
        if self._is_private(message):
            self._send_html(message.chat.id, "Perintah tidak dikenal. Gunakan /help.")

    def on_unsupported(self, message: Any) -> None:
        if self._is_private(message):
            self._send_html(message.chat.id, "Saat ini bot hanya mendukung pesan teks.")

    def on_text(self, message: Any) -> None:
        if not self._is_private(message):
            return  # groups are intentionally ignored (cost control, avoids spam)

        chat_id = message.chat.id
        user_id = self._user_id(message)

        if not self._is_authorized(user_id):
            logger.warning("Unauthorized access attempt user_id=%s", user_id)
            self._send_html(chat_id, "\u26d4 Anda tidak memiliki akses ke bot ini.")
            return

        query = (message.text or "").strip()
        if not query:
            self._send_html(chat_id, "Silakan kirim pertanyaan dalam bentuk teks.")
            return
        if len(query) > self._max_query_chars:
            self._send_html(
                chat_id,
                f"Pertanyaan terlalu panjang "
                f"(maksimal {self._max_query_chars} karakter).",
            )
            return

        if not self._active.try_acquire(user_id):
            self._send_html(
                chat_id, "\u23f3 Permintaan sebelumnya masih diproses. Mohon tunggu."
            )
            return
        try:
            allowed, retry_after = self._limiter.check(user_id)
            if not allowed:
                self._send_html(
                    chat_id,
                    "\u26a0\ufe0f Terlalu banyak permintaan. "
                    f"Coba lagi dalam {int(retry_after) + 1} detik.",
                )
                return
            if not self._jobs.acquire(blocking=False):
                self._send_html(
                    chat_id, "Server sedang sibuk. Coba lagi sebentar lagi."
                )
                return
            try:
                if not self._enforce_daily_quota(chat_id, user_id):
                    return
                self._process(chat_id, user_id, query)
            finally:
                self._jobs.release()
        finally:
            self._active.release(user_id)

    def _process(self, chat_id: int, user_id: int, query: str) -> None:
        # Never log message content: only metadata.
        logger.info("Processing request user_id=%s length=%d", user_id, len(query))

        placeholder_id: int | None = None
        placeholder_lock = threading.Lock()

        def send_research_placeholder() -> None:
            nonlocal placeholder_id
            with placeholder_lock:
                if placeholder_id is not None:
                    return
                try:
                    placeholder = self._bot.send_message(
                        chat_id,
                        "\u23f3 <i>Menganalisis data makro &amp; pasar terkini...</i>",
                        parse_mode="HTML",
                    )
                    placeholder_id = placeholder.message_id
                except Exception:
                    logger.debug("Could not send placeholder", exc_info=True)

        def on_route(route: RouteQuery) -> None:
            if route.category != "CONVERSATIONAL":
                send_research_placeholder()

        supports_on_route = _supports_kwarg(self._engine.run, "on_route")
        supports_history = _supports_kwarg(self._engine.run, "history")
        if not supports_on_route:
            send_research_placeholder()

        user_key = self._pseudonymize_user(user_id)
        history = self._load_history(user_key) if supports_history else []

        result = None
        error_html: str | None = None
        with TypingIndicator(self._bot, chat_id):
            try:
                run_kwargs: dict[str, Any] = {
                    "user_id": user_id,
                    "channel": "telegram",
                }
                if supports_on_route:
                    run_kwargs["on_route"] = on_route
                if supports_history and history:
                    run_kwargs["history"] = history
                result = self._engine.run(query, **run_kwargs)
            except InvalidQueryError as exc:
                error_html = f"\u26a0\ufe0f {html.escape(str(exc))}"
            except Exception:
                error_id = uuid.uuid4().hex[:8]
                logger.exception(
                    "Request failed error_id=%s user_id=%s", error_id, user_id
                )
                error_html = (
                    "\u26a0\ufe0f Terjadi kesalahan saat memproses permintaan. "
                    f"Silakan coba lagi nanti.\nKode: <code>{error_id}</code>"
                )

        self._safe_delete(chat_id, placeholder_id)

        if error_html is not None or result is None:
            self._send_html(chat_id, error_html or "AI tidak menghasilkan jawaban.")
            return

        self._save_turns(user_key, query, result.report)

        rendered_md = result.render_markdown(include_header=False)
        trust_badge = render_trust_badge(result)
        chunk_pairs = render_and_split_telegram_html(rendered_md)

        try:
            for idx, (md_chunk, html_chunk) in enumerate(chunk_pairs):
                if idx == len(chunk_pairs) - 1 and trust_badge:
                    html_chunk = f"{html_chunk}\n\n{trust_badge}"
                self._send_formatted_chunk(chat_id, md_chunk, html_chunk)
                self._sleep(0.5)  # stay under Telegram's per-chat flood limits
        except _TRANSIENT_NETWORK_ERRORS as exc:
            logger.exception(
                "Report could not be delivered: Telegram unreachable (%s). "
                "Check your network/VPN/DNS.",
                type(exc).__name__,
            )
        except Exception:
            logger.exception("Failed to deliver report to chat")
