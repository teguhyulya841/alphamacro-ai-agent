"""Shared Markdown-to-Telegram-HTML conversion and safe chunk splitting.

Splits Markdown into balanced chunks BEFORE rendering to Telegram HTML so tags
such as ``<pre>`` or ``<b>`` are never severed across message boundaries.
"""

from __future__ import annotations

import html
import re

from alphamacro.constants import DISCLAIMER, WIB
from alphamacro.models import AgentResult, AlertEvent, ConfidenceLevel

TELEGRAM_MESSAGE_LIMIT = 4096
DEFAULT_CHUNK_SIZE = 3800  # headroom below Telegram's hard limit

_FENCE_RE = re.compile(r"^\s*```")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^(\s*)[-*+\u2022]\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-+:?$")
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r'\[([^\]\n]+)\]\((https?://[^)\s"<>]+)\)')
_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")
_STRIKE_RE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _format_text(text: str) -> str:
    """Escape HTML entities, then apply inline Markdown formatting."""
    escaped = _escape(text)
    links: list[tuple[str, str]] = []

    def stash(match: re.Match[str]) -> str:
        links.append((match.group(1), match.group(2)))
        return f"\x00{len(links) - 1}\x00"

    escaped = _LINK_RE.sub(stash, escaped)
    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    escaped = _STRIKE_RE.sub(r"<s>\1</s>", escaped)

    def restore(match: re.Match[str]) -> str:
        label, url = links[int(match.group(1))]
        return f'<a href="{url}">{label}</a>'

    return _PLACEHOLDER_RE.sub(restore, escaped)


def _format_inline(text: str) -> str:
    """Handle inline code spans first so their contents are never formatted."""
    parts = _CODE_SPAN_RE.split(text)
    out: list[str] = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            out.append(f"<code>{_escape(part)}</code>")
        else:
            out.append(_format_text(part))
    return "".join(out)


def _render_table(rows: list[str]) -> str:
    rendered: list[str] = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if cells and all(_TABLE_SEP_CELL_RE.match(c) for c in cells):
            continue
        rendered.append(" | ".join(c.replace("**", "").replace("`", "") for c in cells))
    return f"<pre>{_escape(chr(10).join(rendered))}</pre>"


def markdown_to_telegram_html(text: str) -> str:
    """Render a Markdown subset to Telegram-supported HTML."""
    lines = text.replace("\r\n", "\n").replace("\x00", "").split("\n")
    out: list[str] = []
    fence: list[str] = []
    in_fence = False
    i = 0

    def flush_fence() -> None:
        if fence:
            out.append(f"<pre>{_escape(chr(10).join(fence))}</pre>")
        fence.clear()

    while i < len(lines):
        line = lines[i]

        if _FENCE_RE.match(line):
            if in_fence:
                flush_fence()
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            fence.append(line)
            i += 1
            continue

        if _TABLE_ROW_RE.match(line):
            rows: list[str] = []
            while i < len(lines) and _TABLE_ROW_RE.match(lines[i]):
                rows.append(lines[i])
                i += 1
            out.append(_render_table(rows))
            continue

        if heading := _HEADING_RE.match(line):
            out.append(f"<b>{_format_inline(heading.group(1).replace('**', ''))}</b>")
        elif _HR_RE.match(line):
            out.append("\u2500" * 10)
        elif bullet := _BULLET_RE.match(line):
            depth = len(bullet.group(1).replace("\t", "  ")) // 2
            marker = "\u2022" if depth == 0 else "\u25e6"
            out.append(f"{'  ' * depth}{marker} {_format_inline(bullet.group(2))}")
        elif quote := _QUOTE_RE.match(line):
            out.append(f"<blockquote>{_format_inline(quote.group(1))}</blockquote>")
        else:
            out.append(_format_inline(line))
        i += 1

    if in_fence:
        flush_fence()

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _strip_html_tags(text: str) -> str:
    """Fallback plain-text cleaner if Telegram rejects HTML markup."""
    no_tags = re.sub(r"<[^>]+>", "", text)
    return html.unescape(no_tags)


def _hard_wrap(line: str, limit: int) -> list[str]:
    """Split a single over-long line, preferring spaces."""
    if len(line) <= limit:
        return [line]
    pieces: list[str] = []
    rest = line
    while len(rest) > limit:
        cut = rest.rfind(" ", 0, limit)
        cut = cut if cut > limit // 2 else limit
        pieces.append(rest[:cut])
        rest = rest[cut:].lstrip(" ")
    pieces.append(rest)
    return pieces


def split_message(text: str, limit: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Split Markdown into chunks <= ``limit`` chars, keeping code fences balanced."""
    if limit < 100:
        raise ValueError("limit must be >= 100")
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    in_fence = False

    def flush() -> None:
        nonlocal current, size
        if current and current != ["```"]:
            body = "\n".join(current).strip("\n")
            if in_fence:
                body += "\n```"
            if body.strip():
                chunks.append(body)
        current = ["```"] if in_fence else []
        size = sum(len(item) + 1 for item in current)

    for raw_line in text.split("\n"):
        for piece in _hard_wrap(raw_line, limit - 8):
            is_fence = bool(_FENCE_RE.match(piece))
            if size + len(piece) + 1 > limit and current:
                flush()
            if is_fence and in_fence and current == ["```"]:
                current, size, in_fence = [], 0, False
                continue
            current.append(piece)
            size += len(piece) + 1
            if is_fence:
                in_fence = not in_fence
    flush()
    return chunks


def split_telegram_message(text: str, max_len: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Split pre-rendered text cleanly on paragraph/line boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_len:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_len:
        split_at = remaining.rfind("\n\n", 0, max_len)
        if split_at <= 0:
            split_at = remaining.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_len)
        if split_at <= 0:
            split_at = max_len
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def render_and_split_telegram_html(
    md_text: str, limit: int = DEFAULT_CHUNK_SIZE
) -> list[tuple[str, str]]:
    """Split Markdown first, then render each chunk to HTML safely.

    Returns ``(markdown_chunk, html_chunk)`` pairs so HTML tags are never split
    across messages and plain-text fallback stays exact.
    """
    md_chunks = split_message(md_text, limit=limit)
    pairs: list[tuple[str, str]] = []
    for md_chunk in md_chunks:
        html_chunk = markdown_to_telegram_html(md_chunk)
        if len(html_chunk) <= TELEGRAM_MESSAGE_LIMIT:
            pairs.append((md_chunk, html_chunk))
        else:
            pairs.extend(
                (sub_md, markdown_to_telegram_html(sub_md))
                for sub_md in split_message(md_chunk, limit=max(200, limit // 2))
            )
    return pairs


def render_trust_badge(result: AgentResult) -> str:
    """Compact Telegram HTML trust badge rendered only when audit footer is active."""
    if not getattr(result, "show_audit_footer", True):
        return ""

    conf = getattr(result, "confidence", None)
    grounding = getattr(result, "grounding", None)

    if conf is not None:
        if conf.level is ConfidenceLevel.HIGH:
            return "\u2705 <b>Verified</b> \u2014 Data terverifikasi dari sumber tool."
        if conf.level is ConfidenceLevel.MEDIUM:
            return (
                "\u26a0\ufe0f <b>Partially verified</b> \u2014 "
                "Sebagian data terverifikasi; periksa catatan kualitas data."
            )
        return (
            "\u2757 <b>Low confidence, verify manually</b> \u2014 "
            "Verifikasi mandiri pada sumber primer sangat disarankan."
        )

    if grounding is not None and grounding.score is not None:
        if grounding.score >= 0.8 and not grounding.ungrounded:
            return "\u2705 <b>Verified</b> \u2014 Data terverifikasi dari sumber tool."
        if grounding.score >= 0.5:
            return (
                "\u26a0\ufe0f <b>Partially verified</b> \u2014 "
                "Sebagian angka cocok dengan data tool."
            )

    return (
        "\u2757 <b>Low confidence, verify manually</b> \u2014 "
        "Verifikasi mandiri pada sumber primer sangat disarankan."
    )


def format_alert_message(event: AlertEvent) -> str:
    """Render an AlertEvent as clean, scannable Telegram HTML."""
    ts_wib = event.triggered_at.astimezone(WIB).strftime("%d %b %Y, %H:%M WIB")
    coin = html.escape(event.coin_id.upper())
    rule = html.escape(event.rule_id)
    op = html.escape(event.operator.value)
    summary = html.escape(event.summary)
    disclaimer_clean = html.escape(DISCLAIMER.strip("*"))

    lines = [
        f"\U0001f6a8 <b>ALPHA ALERT \u2014 {coin}</b>",
        f"\U0001f552 <i>{ts_wib}</i>",
        "",
        f"\u2022 <b>Rule:</b> <code>{rule}</code> (<code>{op}</code>)",
        f"\u2022 <b>Status:</b> {summary}",
    ]
    if event.cross_validation is not None and event.cross_validation.quotes:
        cv = event.cross_validation
        badge = "\u2705 KONSISTEN" if cv.is_consistent else "\u26a0\ufe0f DIVERGEN"
        lines.append(
            f"\u2022 <b>Multi-Venue:</b> {badge} | Konsensus "
            f"<code>${cv.consensus_price_usd:,.2f}</code> "
            f"(Spread {cv.max_spread_pct:.2f}%)"
        )
    lines.extend(["", "\u2501" * 20, f"<i>{disclaimer_clean}</i>"])
    return "\n".join(lines)


def format_digest_message(result: AgentResult) -> str:
    """Render an AgentResult digest report as aesthetic Telegram HTML."""
    disclaimer_clean = html.escape(DISCLAIMER.strip("*"))
    conf_badge = ""
    if result.confidence is not None:
        lvl = result.confidence.level.value
        emoji = {
            "HIGH": "\U0001f7e2",
            "MEDIUM": "\U0001f7e1",
            "LOW": "\U0001f534",
        }.get(lvl, "\u26aa")
        conf_badge = (
            f" | {emoji} Confidence: <b>{lvl}</b> ({result.confidence.score:.0%})"
        )

    header = [
        "\U0001f4ca <b>ALPHA INTELLIGENCE BRIEF</b>",
        f"\U0001f552 <i>{html.escape(result.analysis_time)}</i> \u2022 Mode: "
        f"<code>{html.escape(result.category)}</code>{conf_badge}",
        "\u2501" * 20,
        "",
    ]

    body_html = markdown_to_telegram_html(result.report.strip())

    footer: list[str] = ["", "\u2501" * 20]
    if result.cross_validations:
        for cv in result.cross_validations:
            badge = "\u2705" if cv.is_consistent else "\u26a0\ufe0f"
            footer.append(
                f"\U0001f6e1\ufe0f <b>Validasi {html.escape(cv.coin_id.upper())}:</b> "
                f"{badge} Konsensus <code>${cv.consensus_price_usd:,.2f}</code> "
                f"(Spread {cv.max_spread_pct:.2f}%)"
            )
    if result.sources:
        top_sources = result.sources[:4]
        links = " \u2022 ".join(
            f'<a href="{html.escape(s.url, quote=True)}">'
            f"{html.escape(s.title[:38])}</a>"
            for s in top_sources
        )
        footer.append(f"\U0001f517 <b>Sumber:</b> {links}")

    footer.extend(["", f"<i>{disclaimer_clean}</i>"])
    return "\n".join(header) + body_html + "\n".join(footer)
