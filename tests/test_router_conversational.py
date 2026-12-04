"""Tests for two-layer conversational routing and safety heuristics."""

from __future__ import annotations

import pytest

from alphamacro.models import Category, RouteQuery
from alphamacro.router import (
    IntentRouter,
    detect_conversational,
    has_research_signal,
)


class ExplodingLLM:
    def invoke(self, _messages):
        raise AssertionError(
            "LLM should not be called for Layer-1 conversational match"
        )


class FixedRouterLLM:
    def __init__(
        self,
        category: Category = "FULL_RESEARCH",
        error: Exception | None = None,
    ):
        self._category: Category = category
        self._error = error
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return RouteQuery(category=self._category, reasoning="llm")


@pytest.mark.parametrize(
    "query",
    [
        "halo",
        "Halo!",
        "Selamat pagi",
        "Terima kasih banyak",
        "makasih ya",
        "kamu bisa apa saja?",
        "who are you?",
        "help",
    ],
)
def test_detect_conversational_positive(query):
    assert detect_conversational(query) is True
    router = IntentRouter(ExplodingLLM())
    route = router.classify(query)
    assert route.category == "CONVERSATIONAL"


@pytest.mark.parametrize(
    "query",
    [
        "harga btc",
        "Halo, berapa harga BTC?",
        "cek rsi eth",
        "CPI hari ini",
        "berita kripto terbaru",
        "halo " + "a" * 60,
        "halo 2026",
    ],
)
def test_detect_conversational_negative_on_research_or_long_or_digits(query):
    assert detect_conversational(query) is False


@pytest.mark.parametrize(
    "query",
    [
        "Analisa BTC dan DXY hari ini",
        "Bagaimana dampak CPI AS ke Ethereum?",
        "Cek RSI 14 Solana",
        "Harga terkini",
    ],
)
def test_has_research_signal_true(query):
    assert has_research_signal(query) is True


def test_router_falls_back_to_layer1_when_llm_fails():
    llm = FixedRouterLLM(error=RuntimeError("timeout"))
    router = IntentRouter(llm)
    assert router.classify("terima kasih").category == "CONVERSATIONAL"
    assert llm.calls == 0


def test_router_uses_llm_for_conceptual_question():
    llm = FixedRouterLLM(category="CONVERSATIONAL")
    router = IntentRouter(llm)
    route = router.classify("Jelaskan secara singkat perbedaan spot dan futures")
    assert route.category == "CONVERSATIONAL"
    assert llm.calls == 1
