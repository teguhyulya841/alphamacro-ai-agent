"""Tests for conversational fast path, post-router guard, and opt-outs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from alphamacro.api.app import create_app
from alphamacro.api.auth import hash_key
from alphamacro.audit import AuditLog
from alphamacro.config import ApiSettings
from alphamacro.engine import AlphaMacroEngine
from alphamacro.models import Category, RouteQuery


class FakeChatLLM:
    def __init__(self, reply: str = "Halo! Ada yang bisa saya bantu?", error=None):
        self._reply = reply
        self._error = error
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return SimpleNamespace(content=self._reply)


class ExplodingAgentFactory:
    def __init__(self):
        self.called = False

    def __call__(self, _category: str, _now: str):
        self.called = True
        raise AssertionError("Research agent must not run on conversational fast path")


class StubAgent:
    def __init__(self, text: str = "Laporan riset lengkap."):
        self._text = text
        self.called = False

    def invoke(self, _payload, config=None):
        self.called = True
        return {"messages": [SimpleNamespace(type="ai", content=self._text)]}


class StaticRouter:
    def __init__(self, category: Category):
        self._category = category

    def classify(self, _query: str) -> RouteQuery:
        return RouteQuery(category=self._category, reasoning="stub")


def test_conversational_fast_path_skips_tools_and_footer(settings, tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl", salt="salt-fastpath-123")
    chat_llm = FakeChatLLM("Halo! Saya siap membantu riset makro dan kripto Anda.")
    factory = ExplodingAgentFactory()
    routed: list[str] = []

    engine = AlphaMacroEngine(
        settings,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=factory,
        audit=log,
    )
    result = engine.run(
        "halo",
        user_id=7,
        channel="telegram",
        on_route=lambda r: routed.append(r.category),
    )

    assert routed == ["CONVERSATIONAL"]
    assert factory.called is False
    assert chat_llm.calls == 1
    assert result.category == "CONVERSATIONAL"
    assert result.show_audit_footer is False
    assert result.grounding is None
    assert result.confidence is None
    assert result.render_markdown() == result.report

    records = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["category"] == "CONVERSATIONAL"
    assert records[0]["fast_path"] is True


def test_post_router_guard_overrides_conversational_on_asset_mention(settings):
    chat_llm = FakeChatLLM("seharusnya tidak dipanggil")
    agent = StubAgent("Harga BTC saat ini...")
    engine = AlphaMacroEngine(
        settings,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=lambda _c, _n: agent,
    )

    result = engine.run("halo btc")
    assert result.category == "FULL_RESEARCH"
    assert agent.called is True
    assert chat_llm.calls == 0
    assert result.show_audit_footer is True


def test_conversational_flags_leaked_price_in_compliance(settings):
    chat_llm = FakeChatLLM("Harga BTC sekarang $95,000 dan target $120,000.")
    engine = AlphaMacroEngine(
        settings,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=ExplodingAgentFactory(),
    )

    result = engine.run("jelaskan konsep spot")
    assert result.category == "CONVERSATIONAL"
    assert any("Target harga" in flag for flag in result.compliance_flags)


def test_conversational_llm_failure_returns_static_fallback(settings):
    chat_llm = FakeChatLLM(error=RuntimeError("503 unavailable"))
    engine = AlphaMacroEngine(
        settings,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=ExplodingAgentFactory(),
    )

    result = engine.run("halo")
    assert result.category == "CONVERSATIONAL"
    assert "Alpha Intelligence Mentor" in result.report
    assert result.show_audit_footer is False


def test_allow_conversational_false_forces_research_pipeline(settings):
    chat_llm = FakeChatLLM("tidak dipakai")
    agent = StubAgent("Hasil riset")
    engine = AlphaMacroEngine(
        settings,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=lambda _c, _n: agent,
    )

    result = engine.run("halo", allow_conversational=False)
    assert result.category == "FULL_RESEARCH"
    assert agent.called is True
    assert result.show_audit_footer is True


def test_api_analyze_disables_conversational_fast_path(settings):
    agent = StubAgent("Analisis API penuh")
    engine = AlphaMacroEngine(
        settings,
        llm=FakeChatLLM("tidak dipakai"),
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=lambda _c, _n: agent,
    )
    raw_key = "secret-api-key-123"
    api_cfg = ApiSettings(api_key_hashes={"tester": hash_key(raw_key)})
    app = create_app(engine, api_cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/analyze",
            headers={"X-API-Key": raw_key},
            json={"query": "halo"},
        )
    assert resp.status_code == 200
    assert resp.json()["category"] == "FULL_RESEARCH"
    assert agent.called is True


@pytest.mark.parametrize("enabled", [False, True])
def test_conversational_enabled_setting_toggle(settings, enabled):
    cfg = settings.model_copy(update={"conversational_enabled": enabled})
    agent = StubAgent("Riset")
    chat_llm = FakeChatLLM("Chat")
    engine = AlphaMacroEngine(
        cfg,
        llm=chat_llm,
        tools=[],
        router=StaticRouter("CONVERSATIONAL"),
        agent_factory=lambda _c, _n: agent,
    )
    result = engine.run("halo")
    if enabled:
        assert result.category == "CONVERSATIONAL"
        assert chat_llm.calls == 1
    else:
        assert result.category == "FULL_RESEARCH"
        assert agent.called is True
