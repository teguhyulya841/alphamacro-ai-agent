import pytest

from alphamacro.grounding import extract_mentions, verify_numeric_grounding

TOOL = (
    "CRYPTO MARKET DATA: Bitcoin (BTC)\nPrice USD: $98,512.34\n24H Change: -2.46%\n"
    "Market Cap: $1,950,000,000,000.00\nRSI 14: 58.32\n"
    "Retrieved At: 2026-11-14 10:00:00 WIB"
)


def check(report, tool=TOOL, **kw):
    return verify_numeric_grounding(report, [tool], **kw)


@pytest.mark.parametrize(
    "report",
    [
        "Harga Bitcoin $98,512.34 saat ini.",  # exact (US format)
        "Harga Bitcoin $98.512,34 saat ini.",  # Indonesian separators
        "Harga sekitar $98.5K.",  # rounded with magnitude suffix
        "Harga sekitar 98,5 ribu dolar.",
        "Turun 2.46% dalam 24 jam.",  # sign dropped, direction is in words
        "Market cap $1.95T.",
        "RSI 14 berada di 58.32.",
        "Harga $98.512.",  # thousands separator, no decimals
    ],
)
def test_grounded_numbers_pass(report):
    result = check(report)
    assert result.total >= 1
    assert result.verified == result.total, result.ungrounded


@pytest.mark.parametrize(
    "report",
    [
        "Harga $105,000.",
        "RSI saat ini di 71.2.",
        "Naik 7.5% hari ini.",
        "Market cap $2.5T.",
    ],
)
def test_fabricated_numbers_flagged(report):
    result = check(report)
    assert result.verified == 0
    assert result.ungrounded


def test_ignored_noise():
    report = (
        "1. Ringkasan\n2. Risiko\nPada 14 November 2026 pukul 21:50 WIB, tahun 2026. "
        "Dalam 30 hari terakhir ada 3 skenario. "
        "Lihat [CPI 2025](https://x.com/a/123456). "
        "Yield 10Y dan M2 relevan. 2026-11-14."
    )
    assert check(report).total == 0


def test_technical_indicator_parameters_and_timeframes_ignored():
    tech_tool = (
        "TECHNICAL INDICATORS: BTC (4H)\n"
        "Price: $98,512.34\nRSI(14): 32.32\nSMA(50): $96,400.00\n"
        "SMA(200): $88,120.50\nEMA(21): $97,850.10\nATR(14): $1,420.00\n"
        "MACD(12,26,9): -215.40\nBollinger(20,2) Upper: $101,200.00"
    )
    report = (
        "Pada timeframe 4H (dan konfirmasi 1D serta 15m), RSI 14 tercatat di 32,32. "
        "Harga berada di atas SMA 50 ($96,400), SMA 200 ($88,120.50), dan EMA 21 "
        "($97,850.10). ATR 14 sebesar $1,420 sementara MACD (12, 26, 9) di -215.40 "
        "dan Bollinger (20, 2) atas pada $101,200."
    )
    result = verify_numeric_grounding(report, [tech_tool])
    assert result.total == 7
    assert result.verified == 7
    assert result.score == 1.0
    assert result.ungrounded == []


def test_indicator_parameters_edge_cases():
    report = (
        "Evaluasi RSI(14), MA 200, EMA-12, Stoch(14, 3, 3), serta TF 4h tanpa nilai."
    )
    assert check(report).total == 0


def test_score_and_listing():
    result = check("Harga $98,512.34 dan RSI 58.32 tetapi target $120,000 dan 9.9%.")
    assert (result.total, result.verified) == (4, 2)
    assert result.score == 0.5
    assert result.ungrounded == ["$120,000", "9.9%"]


def test_no_numbers_means_no_score():
    assert check("Pasar cenderung berhati-hati.").score is None


def test_no_tool_data_means_everything_unverified():
    result = verify_numeric_grounding("Harga $98,512.34", [])
    assert result.verified == 0 and result.score == 0.0


def test_tolerance_is_configurable():
    assert check("Harga $98.900", rel_tol=0.001).verified == 0  # 0.39% away
    assert check("Harga $98.900", rel_tol=0.01).verified == 1
    assert check("Harga $98.600", rel_tol=0.001).verified == 1  # 0.09% away


def test_ambiguous_separator_reads_both_ways():
    candidates = {round(v, 3) for v, _ in extract_mentions("98.500")[0].candidates}
    assert candidates == {98500.0, 98.5}


hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402


@given(
    indicator=st.sampled_from(["RSI", "SMA", "EMA", "MA", "ATR", "ADX", "CCI", "MFI"]),
    period=st.integers(min_value=11, max_value=250),
    timeframe=st.sampled_from(["1m", "5m", "15m", "30m", "1h", "4h", "4H", "1D", "1W"]),
    actual_val=st.floats(
        min_value=11.0, max_value=99999.0, allow_nan=False, allow_infinity=False
    ),
)
def test_property_indicator_params_never_pollute_grounding(
    indicator: str, period: int, timeframe: str, actual_val: float
) -> None:
    formatted_val = f"{actual_val:.2f}"
    tool_out = f"Metric: {formatted_val}"
    report = (
        f"Pada timeframe {timeframe}, indikator {indicator} {period} "
        f"berada di level {formatted_val}."
    )
    res = verify_numeric_grounding(report, [tool_out])
    assert res.total == 1
    assert res.verified == 1
    assert res.score == 1.0
