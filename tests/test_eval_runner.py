"""Tests for the deterministic evaluation runner and benchmark datasets."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from scripts.run_eval import (
    DEFAULT_QUESTIONS_PATH,
    DEFAULT_RECORDINGS_PATH,
    EvalCase,
    evaluate_recorded_suite,
    evaluate_trace,
    load_questions,
    load_recordings,
    main,
)

EXPECTED_CATEGORIES = {
    "MACRO",
    "CRYPTO_MARKET",
    "TECHNICAL",
    "FULL_RESEARCH",
    "CONVERSATIONAL",
}


def test_questions_and_recordings_datasets_are_complete() -> None:
    """Every benchmark question must have a valid category and recorded trace."""
    cases = load_questions(DEFAULT_QUESTIONS_PATH)
    traces = load_recordings(DEFAULT_RECORDINGS_PATH)

    assert len(cases) >= 25
    categories = {c.expected_category for c in cases}
    assert categories == EXPECTED_CATEGORIES

    case_ids = [c.case_id for c in cases]
    assert len(case_ids) == len(set(case_ids)), "Duplicate case IDs found"

    for case in cases:
        assert case.case_id in traces, f"Missing trace for {case.case_id}"
        trace = traces[case.case_id]
        assert "route" in trace
        assert "messages" in trace or "conversational_reply" in trace


def test_recorded_evaluation_suite_passes_all_cases() -> None:
    """Full recorded evaluation suite must pass deterministically offline."""
    report = evaluate_recorded_suite(
        questions_path=DEFAULT_QUESTIONS_PATH,
        recordings_path=DEFAULT_RECORDINGS_PATH,
    )
    assert report.mode == "recorded"
    assert report.total >= 25
    assert report.failed == 0, [
        (r.case_id, r.reasons) for r in report.results if not r.passed
    ]
    assert report.passed == report.total


def test_evaluate_trace_detects_failures() -> None:
    """Runner flags wrong category, missing tool, low grounding, and compliance."""
    case = EvalCase(
        case_id="sample_01",
        query="Cek harga BTC",
        expected_category="CRYPTO",
        expected_tools=["get_crypto_price"],
        min_grounding_score=0.8,
        max_compliance_flags=0,
    )
    bad_trace = {
        "route": {"category": "MACRO"},
        "messages": [
            {"type": "tool", "name": "other_tool", "content": "BTC price: 90000"},
            {
                "type": "ai",
                "content": "Harga BTC 123456 dan jaminan profit pasti naik!",
            },
        ],
    }

    result = evaluate_trace(case, bad_trace)
    assert not result.passed
    assert any("category mismatch" in r for r in result.reasons)
    assert any("missing expected tools" in r for r in result.reasons)
    assert any("grounding score" in r for r in result.reasons)
    assert any("compliance flags" in r for r in result.reasons)


def test_cli_main_writes_report_and_returns_exit_codes(tmp_path: Path) -> None:
    """CLI exits 0 on passing suite, writes JSON report, and exits 1 on failure."""
    out_file = tmp_path / "report.json"
    exit_code = main(
        [
            "--mode",
            "recorded",
            "--case",
            "macro_01",
            "--output",
            str(out_file),
        ]
    )
    assert exit_code == 0
    assert out_file.exists()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["mode"] == "recorded"
    assert payload["total"] == 1
    assert payload["passed"] == 1

    bad_questions = tmp_path / "bad_questions.yaml"
    bad_questions.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "id": "nonexistent_case",
                        "query": "test",
                        "expected_category": "MACRO",
                        "expected_tools": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    fail_code = main(
        [
            "--mode",
            "recorded",
            "--questions",
            str(bad_questions),
        ]
    )
    assert fail_code == 1
