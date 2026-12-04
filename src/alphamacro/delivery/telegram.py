"""Async Telegram Bot API delivery client with aesthetic HTML formatting."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from alphamacro.formatting import (
    _strip_html_tags,
    format_alert_message,
    format_digest_message,
    markdown_to_telegram_html,
    split_telegram_message,
)
from alphamacro.infra.http import create_async_client
from alphamacro.models import DeliveryReceipt

logger = logging.getLogger(__name__)

__all__ = [
    "TelegramDeliveryClient",
    "_strip_html_tags",
    "format_alert_message",
    "format_digest_message",
    "markdown_to_telegram_html",
    "split_telegram_message",
]


class TelegramDeliveryClient:
    """Async Telegram Bot API client that never leaks the bot token in errors."""

    BASE_URL = "[https://api.telegram.org](https://api.telegram.org)"

    def __init__(
        self,
        bot_token: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        token = (bot_token or "").strip()
        if not token:
            raise ValueError("Telegram bot token tidak boleh kosong.")
        self._token = token
        self._max_retries = max_retries
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else create_async_client(base_url=self.BASE_URL, timeout_s=timeout_s)
        )

    async def _post_chunk(
        self,
        chat_id: str,
        text: str,
        parse_mode: str | None,
    ) -> None:
        path = f"/bot{self._token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": str(chat_id),
            "text": text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(path, json=payload)
                if response.status_code == 400 and parse_mode is not None:
                    fallback_payload = dict(payload)
                    fallback_payload.pop("parse_mode", None)
                    fallback_payload["text"] = _strip_html_tags(text)
                    fallback_resp = await self._client.post(path, json=fallback_payload)
                    fallback_resp.raise_for_status()
                    return
                if (
                    response.status_code in {429, 500, 502, 503, 504}
                    and attempt < self._max_retries
                ):
                    await asyncio.sleep(0.3 * (2**attempt))
                    continue
                response.raise_for_status()
                return  # noqa: TRY300
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                raise RuntimeError(
                    f"Telegram API mengembalikan HTTP {status}."
                ) from None
            except httpx.RequestError as exc:
                if attempt >= self._max_retries:
                    raise RuntimeError(
                        f"Gagal terhubung ke Telegram API ({type(exc).__name__})."
                    ) from None
                await asyncio.sleep(0.3 * (2**attempt))

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        parse_mode: str | None = "HTML",
    ) -> DeliveryReceipt:
        """Send formatted message to ``chat_id``, auto-splitting long reports."""
        target = str(chat_id).strip()
        if not target:
            return DeliveryReceipt(
                channel="telegram",
                target="",
                delivered=False,
                chunks_sent=0,
                error="chat_id tidak boleh kosong.",
            )
        chunks = split_telegram_message(text)
        if not chunks:
            return DeliveryReceipt(
                channel="telegram",
                target=target,
                delivered=False,
                chunks_sent=0,
                error="Pesan kosong.",
            )

        sent = 0
        try:
            for chunk in chunks:
                await self._post_chunk(target, chunk, parse_mode=parse_mode)
                sent += 1
            return DeliveryReceipt(
                channel="telegram",
                target=target,
                delivered=True,
                chunks_sent=sent,
            )
        except Exception as exc:
            logger.warning(
                "Telegram delivery failed target=%s sent=%d/%d: %s",
                target,
                sent,
                len(chunks),
                exc,
            )
            return DeliveryReceipt(
                channel="telegram",
                target=target,
                delivered=False,
                chunks_sent=sent,
                error=str(exc),
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
