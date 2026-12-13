from types import SimpleNamespace

import pytest
import requests
from telebot.apihelper import ApiTelegramException

from alphamacro.config import BotSettings, StateSettings
from alphamacro.exceptions import InvalidQueryError
from alphamacro.infra.state import build_state
from alphamacro.models import (
    AgentResult,
    ConfidenceLevel,
    ConfidenceReport,
    RouteQuery,
    Source,
    StateBackend,
)
from alphamacro.telegram_bot.handlers import BotController
from alphamacro.telegram_bot.throttle import (
    ActiveUserRegistry,
    SlidingWindowRateLimiter,
)


class FakeBot:
    def __init__(self, fail_html_once=False):
        self.sent, self.deleted, self.actions = [], [], []
        self._fail_html_once = fail_html_once

    def send_message(self, chat_id, text, **kwargs):
        if (
            self._fail_html_once
            and kwargs.get("parse_mode") == "HTML"
            and "<b>" in text
        ):
            self._fail_html_once = False
            raise ApiTelegramException(
                "sendMessage", None,
                {"error_code": 400, "description": "Bad Request: can't parse entities"},
            )  # fmt: skip
        self.sent.append((chat_id, text, kwargs))
        return SimpleNamespace(message_id=len(self.sent))

    def delete_message(self, chat_id, message_id):
        self.deleted.append((chat_id, message_id))

    def send_chat_action(self, chat_id, action):
        self.actions.append((chat_id, action))


class FakeEngine:
    def __init__(self, error=None, category="MACRO", conversational=False, state=None):
        self.error = error
        self.category = category
        self.conversational = conversational
        self.state = state
        self.calls = []
        self.history_calls = []

    def run(self, query, **kwargs):
        self.calls.append(query)
        self.history_calls.append(list(kwargs.get("history") or []))
        on_route = kwargs.get("on_route")
        if on_route is not None:
            on_route(RouteQuery(category=self.category, reasoning="test"))
        if self.error:
            raise self.error
        if self.conversational:
            return AgentResult(
                query,
                "CONVERSATIONAL",
                "sapaan",
                "now",
                "Halo! Ada yang bisa dibantu?",
                show_audit_footer=False,
            )
        return AgentResult(
            "q",
            self.category,
            "r",
            "now",
            "## Ringkasan\n**BTC** stabil",
            sources=[
                Source("CG", "[https://www.coingecko.com](https://www.coingecko.com)")
            ],
            confidence=ConfidenceReport(
                level=ConfidenceLevel.HIGH,
                score=0.95,
                grounding_score=1.0,
                observation_count=1,
            ),
            show_audit_footer=True,
        )


def make_message(text="harga btc", user_id=42, chat_type="private"):
    return SimpleNamespace(
        chat=SimpleNamespace(id=user_id, type=chat_type),
        from_user=SimpleNamespace(id=user_id),
        text=text,
    )


def controller(engine=None, bot=None, allowed=frozenset(), rate=5, max_chars=100):
    settings = BotSettings(
        telegram_token="x",
        allowed_user_ids=frozenset(allowed),
        rate_limit_per_minute=rate,
    )
    bot = bot or FakeBot()
    engine = engine or FakeEngine()
    ctrl = BotController(
        bot, engine, settings, max_query_chars=max_chars,
        limiter=SlidingWindowRateLimiter(rate), active_users=ActiveUserRegistry(),
        sleep=lambda _s: None,
    )  # fmt: skip
    return ctrl, bot, engine


def texts(bot):
    return [t for _, t, _ in bot.sent]


def test_success_flow_sends_html_trust_badge_and_cleans_placeholder():
    ctrl, bot, engine = controller()
    ctrl.on_text(make_message())
    assert engine.calls == ["harga btc"]
    assert bot.deleted  # placeholder removed
    report = next(t for t in texts(bot) if "Ringkasan" in t)
    assert "<b>Ringkasan</b>" in report
    assert "<b>Verified</b>" in report
    assert any(kw.get("parse_mode") == "HTML" for _, _, kw in bot.sent)
    assert any("Sumber" in t for t in texts(bot))


def test_conversational_skips_placeholder_and_trust_badge():
    ctrl, bot, _ = controller(
        engine=FakeEngine(category="CONVERSATIONAL", conversational=True)
    )
    ctrl.on_text(make_message("halo"))
    assert len(bot.sent) == 1
    assert bot.deleted == []
    assert not any("Menganalisis" in t for t in texts(bot))
    assert "Verified" not in texts(bot)[0]
    assert "Halo! Ada yang bisa dibantu?" in texts(bot)[0]


def test_conversation_memory_redacts_pii_passes_history_and_resets():
    bundle = build_state(StateSettings(backend=StateBackend.MEMORY))
    engine = FakeEngine(category="CONVERSATIONAL", conversational=True, state=bundle)
    ctrl, bot, _ = controller(engine=engine, max_chars=1000)

    # Turn 1: contains PII email that must be redacted in stored history
    ctrl.on_text(make_message("Halo, email saya user@example.com"))
    assert engine.history_calls[0] == []

    # Turn 2: follow-up receives redacted turn 1 + assistant summary
    ctrl.on_text(make_message("Jelaskan soal RSI"))
    second_hist = engine.history_calls[1]
    assert len(second_hist) == 2
    assert second_hist[0].role == "user"
    assert "user@example.com" not in second_hist[0].text
    assert "[EMAIL]" in second_hist[0].text
    assert second_hist[1].role == "assistant"
    assert "Halo! Ada yang bisa dibantu?" in second_hist[1].text

    # /reset clears memory for the user
    ctrl.on_reset(make_message("/reset"))
    assert "dihapus" in texts(bot)[-1]

    # Turn 3: history is empty again after /reset
    ctrl.on_text(make_message("Mulai baru"))
    assert engine.history_calls[2] == []


def test_internal_errors_are_not_leaked():
    ctrl, bot, _ = controller(
        engine=FakeEngine(error=RuntimeError("api_key=SECRET123"))
    )
    ctrl.on_text(make_message())
    message = texts(bot)[-1]
    assert "SECRET123" not in message
    assert "RuntimeError" not in message
    assert "Kode:" in message


def test_invalid_query_message_is_shown():
    ctrl, bot, _ = controller(
        engine=FakeEngine(error=InvalidQueryError("Pertanyaan kosong <x>"))
    )
    ctrl.on_text(make_message())
    assert "Pertanyaan kosong &lt;x&gt;" in texts(bot)[-1]


def test_unauthorized_user_blocked():
    ctrl, bot, engine = controller(allowed={1})
    ctrl.on_text(make_message(user_id=42))
    assert engine.calls == []
    assert "tidak memiliki akses" in texts(bot)[-1]


def test_allowed_user_passes():
    ctrl, _, engine = controller(allowed={42})
    ctrl.on_text(make_message(user_id=42))
    assert engine.calls


def test_rate_limit_enforced():
    ctrl, bot, engine = controller(rate=1)
    ctrl.on_text(make_message())
    ctrl.on_text(make_message())
    assert len(engine.calls) == 1
    assert "Terlalu banyak" in texts(bot)[-1]


def test_concurrent_request_from_same_user_rejected():
    ctrl, bot, engine = controller()
    ctrl._active.try_acquire(42)
    ctrl.on_text(make_message())
    assert engine.calls == []
    assert "masih diproses" in texts(bot)[-1]


def test_query_too_long_rejected():
    ctrl, bot, engine = controller()
    ctrl.on_text(make_message(text="x" * 101))
    assert engine.calls == []
    assert "terlalu panjang" in texts(bot)[-1]


def test_group_messages_ignored():
    ctrl, bot, engine = controller()
    ctrl.on_text(make_message(chat_type="group"))
    assert engine.calls == [] and bot.sent == []


def test_html_rejection_falls_back_to_plain_text():
    ctrl, bot, _ = controller(bot=FakeBot(fail_html_once=True))
    ctrl.on_text(make_message())
    plain = [kw for _, t, kw in bot.sent if "Ringkasan" in t and "parse_mode" not in kw]
    assert plain, "expected a plain-text resend"


@pytest.mark.parametrize(
    "handler",
    ["on_start", "on_about", "on_reset", "on_unknown_command", "on_unsupported"],
)
def test_static_handlers_reply_in_private(handler):
    ctrl, bot, _ = controller()
    getattr(ctrl, handler)(make_message())
    assert len(bot.sent) == 1


class FlakyBot(FakeBot):
    """Fails the first N send_message calls with a connection error."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def send_message(self, chat_id, text, **kwargs):
        if "Menganalisis" not in text and self.failures > 0:
            self.failures -= 1
            raise requests.exceptions.ConnectionError("reset")
        return super().send_message(chat_id, text, **kwargs)


def test_delivery_retries_transient_network_errors():
    ctrl, bot, _ = controller(bot=FlakyBot(failures=2))
    ctrl.on_text(make_message())
    assert any("Ringkasan" in t for t in texts(bot))


def test_delivery_gives_up_quietly_after_retries(caplog):
    ctrl, bot, _ = controller(bot=FlakyBot(failures=99))
    ctrl.on_text(make_message())  # must not raise
    assert not any("Ringkasan" in t for t in texts(bot))
    assert "Telegram unreachable" in caplog.text
