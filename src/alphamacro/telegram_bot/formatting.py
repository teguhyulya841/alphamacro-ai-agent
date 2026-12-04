"""Backward-compatible re-exports from ``alphamacro.formatting``."""

from alphamacro.formatting import (
    DEFAULT_CHUNK_SIZE,
    TELEGRAM_MESSAGE_LIMIT,
    _escape,
    _format_inline,
    _format_text,
    _hard_wrap,
    _render_table,
    _strip_html_tags,
    markdown_to_telegram_html,
    render_and_split_telegram_html,
    render_trust_badge,
    split_message,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "TELEGRAM_MESSAGE_LIMIT",
    "_escape",
    "_format_inline",
    "_format_text",
    "_hard_wrap",
    "_render_table",
    "_strip_html_tags",
    "markdown_to_telegram_html",
    "render_and_split_telegram_html",
    "render_trust_badge",
    "split_message",
]
