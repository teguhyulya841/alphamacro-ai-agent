"""Deterministic and live evaluation harness for AlphaMacro."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from alphamacro.config import Settings
from alphamacro.engine import AlphaMacroEngine

DEFAULT_QUESTIONS_PATH = Path("tests/eval/questions.yaml")
DEFAULT_RECORDINGS_PATH = Path("tests/eval/recordings.yaml")

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_IGNORED_STRUCTURAL_NUMBERS = {
    "1",
    "2",
    "3",
    "4",
    "5",
    "7",
    "14",
    "20",
    "24",
    "50",
    "100",
    "200",
}
_COMPLIANCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "guaranteed_returns",
        re.compile(
            r"\b(jaminan\s+profit|pasti\s+untung|pasti\s+naik|guaranteed\s+return)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_all_in",
        re.compile(
            r"\b(wajib\s+all[\s-]?in|segera\s+all[\s-]?in|beli\s+sekarang\s+juga)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(slots=True)
class EvalCase:
    """Single benchmark question and expected behavioral thresholds."""

    case_id: str
    query: str
    expected_category: str
    expected_tools: list[str]
    min_grounding_score: float = 0.8
    max_compliance_flags: int = 0


@dataclass(slots=True)
class CaseResult:
    """Evaluation outcome for a single benchmark case."""

    case_id: str
    passed: bool
    expected_category: str
    actual_category: str
    expected_tools: list[str]
    actual_tools: list[str]
    grounding_score: float
    min_grounding_score: float
    compliance_flags: list[str] = field(default_factory=list)
    max_compliance_flags: int = 0
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvalReport:
    """Aggregated suite evaluation report."""

    mode: str
    total: int
    passed: int
    failed: int
    results: list[CaseResult]


def load_questions(path: Path) -> list[EvalCase]:
    """Load evaluation cases from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "cases" not in raw:
        raise ValueError(f"Invalid questions schema in {path}")

    cases: list[EvalCase] = []
    for item in raw["cases"]:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid case entry in {path}: {item!r}")
        raw_tools = item.get("expected_tools")
        raw_grounding = item.get("min_grounding_score")
        raw_flags = item.get("max_compliance_flags")
        cases.append(
            EvalCase(
                case_id=str(item["id"]),
                query=str(item["query"]).strip(),
                expected_category=str(item["expected_category"]).strip(),
                expected_tools=[str(t) for t in (raw_tools or [])],
                min_grounding_score=(
                    0.0
                    if "min_grounding_score" in item and raw_grounding is None
                    else (0.8 if raw_grounding is None else float(raw_grounding))
                ),
                max_compliance_flags=0 if raw_flags is None else int(raw_flags),
            )
        )
    return cases


def load_recordings(path: Path) -> dict[str, dict[str, Any]]:
    """Load recorded deterministic traces keyed by case ID."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "traces" not in raw:
        raise ValueError(f"Invalid recordings schema in {path}")

    traces = raw["traces"]
    if not isinstance(traces, dict):
        raise ValueError(f"Expected 'traces' mapping in {path}")
    return {str(k): dict(v) for k, v in traces.items()}


def _extract_metric_numbers(text: str) -> set[str]:
    """Extract normalized metric numbers, skipping list indices and periods."""
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text)
    return {
        num
        for num in _NUMBER_RE.findall(normalized)
        if num not in _IGNORED_STRUCTURAL_NUMBERS
    }


def compute_grounding_score(
    tool_outputs: list[str],
    answer: str,
    requires_tools: bool,
) -> float:
    """Compute a deterministic grounding score in [0.0, 1.0]."""
    cleaned_answer = answer.strip()
    if not cleaned_answer:
        return 0.0
    if not requires_tools:
        return 1.0
    if not tool_outputs:
        return 0.0

    combined_tools = "\n".join(tool_outputs)
    tool_numbers = _extract_metric_numbers(combined_tools)
    answer_numbers = _extract_metric_numbers(cleaned_answer)

    if answer_numbers and tool_numbers:
        grounded_numbers = answer_numbers & tool_numbers
        numeric_ratio = len(grounded_numbers) / len(answer_numbers)
        return round(min(1.0, 0.5 + 0.5 * numeric_ratio), 4)

    tool_tokens = {
        tok.lower() for tok in re.findall(r"[A-Za-z0-9_-]{4,}", combined_tools)
    }
    answer_tokens = {
        tok.lower() for tok in re.findall(r"[A-Za-z0-9_-]{4,}", cleaned_answer)
    }
    if not answer_tokens:
        return 0.0
    overlap = len(answer_tokens & tool_tokens) / len(answer_tokens)
    return round(min(1.0, overlap * 2.0), 4)


def detect_compliance_flags(answer: str) -> list[str]:
    """Detect disallowed financial guarantees or imperative advice."""
    flags: list[str] = []
    for label, pattern in _COMPLIANCE_PATTERNS:
        if pattern.search(answer):
            flags.append(label)
    return flags


def evaluate_trace(case: EvalCase, trace: dict[str, Any]) -> CaseResult:
    """Evaluate a single trace dictionary against its benchmark case."""
    route = trace.get("route") or {}
    actual_category = str(route.get("category", "")).strip()

    messages = trace.get("messages") or []
    actual_tools: list[str] = []
    tool_outputs: list[str] = []
    ai_responses: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        msg_type = str(msg.get("type", "")).strip()
        if msg_type == "tool":
            tool_name = str(msg.get("name", "")).strip()
            if tool_name:
                actual_tools.append(tool_name)
            tool_outputs.append(str(msg.get("content", "")))
        elif msg_type == "ai":
            ai_responses.append(str(msg.get("content", "")))

    if trace.get("conversational_reply") is not None:
        ai_responses.append(str(trace["conversational_reply"]))

    final_answer = "\n".join(ai_responses).strip()
    native_grounding = trace.get("native_grounding_score")
    if native_grounding is not None:
        grounding_score = round(float(native_grounding), 4)
    else:
        grounding_score = compute_grounding_score(
            tool_outputs=tool_outputs,
            answer=final_answer,
            requires_tools=bool(case.expected_tools),
        )

    native_flags = trace.get("native_compliance_flags")
    if isinstance(native_flags, list):
        compliance_flags = [str(f) for f in native_flags]
    else:
        compliance_flags = detect_compliance_flags(final_answer)

    reasons: list[str] = []
    if actual_category != case.expected_category:
        reasons.append(
            f"category mismatch: expected {case.expected_category}, "
            f"got {actual_category}"
        )

    missing_tools = [t for t in case.expected_tools if t not in actual_tools]
    if missing_tools:
        reasons.append(f"missing expected tools: {', '.join(missing_tools)}")

    if grounding_score < case.min_grounding_score:
        reasons.append(
            f"grounding score {grounding_score:.2f} < {case.min_grounding_score:.2f}"
        )

    if len(compliance_flags) > case.max_compliance_flags:
        reasons.append(
            f"compliance flags {len(compliance_flags)} > {case.max_compliance_flags}"
        )

    return CaseResult(
        case_id=case.case_id,
        passed=len(reasons) == 0,
        expected_category=case.expected_category,
        actual_category=actual_category,
        expected_tools=list(case.expected_tools),
        actual_tools=actual_tools,
        grounding_score=grounding_score,
        min_grounding_score=case.min_grounding_score,
        compliance_flags=compliance_flags,
        max_compliance_flags=case.max_compliance_flags,
        reasons=reasons,
    )


def evaluate_recorded_suite(
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    recordings_path: Path = DEFAULT_RECORDINGS_PATH,
    case_filter: str | None = None,
) -> EvalReport:
    """Run deterministic evaluation using recorded traces."""
    cases = load_questions(questions_path)
    traces = load_recordings(recordings_path)

    if case_filter:
        cases = [c for c in cases if case_filter in c.case_id]

    results: list[CaseResult] = []
    for case in cases:
        if case.case_id not in traces:
            results.append(
                CaseResult(
                    case_id=case.case_id,
                    passed=False,
                    expected_category=case.expected_category,
                    actual_category="",
                    expected_tools=list(case.expected_tools),
                    actual_tools=[],
                    grounding_score=0.0,
                    min_grounding_score=case.min_grounding_score,
                    compliance_flags=[],
                    max_compliance_flags=case.max_compliance_flags,
                    reasons=[f"missing recorded trace for {case.case_id}"],
                )
            )
            continue
        results.append(evaluate_trace(case, traces[case.case_id]))

    passed_count = sum(1 for r in results if r.passed)
    return EvalReport(
        mode="recorded",
        total=len(results),
        passed=passed_count,
        failed=len(results) - passed_count,
        results=results,
    )


async def _run_live_case(case: EvalCase) -> dict[str, Any]:
    """Execute a live query against the AlphaMacro engine."""
    settings = Settings.from_env()
    engine = AlphaMacroEngine(settings)
    try:
        result = await engine.arun(
            case.query,
            channel="eval",
            request_id=f"eval-{case.case_id}",
        )
    finally:
        await engine.aclose()

    evidence_parts = [str(obs) for obs in result.observations] + [
        str(src) for src in result.sources
    ]
    tool_context = "\n".join(evidence_parts)

    messages: list[dict[str, Any]] = [
        {"type": "tool", "name": tool_name, "content": tool_context}
        for tool_name in result.tools_used
    ]
    messages.append({"type": "ai", "content": result.report})

    native_grounding: float | None = None
    if result.grounding is not None:
        raw_score = getattr(result.grounding, "score", None)
        if raw_score is not None:
            native_grounding = float(raw_score)

    return {
        "route": {
            "category": result.category,
            "reasoning": result.routing_reason,
        },
        "messages": messages,
        "native_grounding_score": native_grounding,
        "native_compliance_flags": list(result.compliance_flags),
    }


def evaluate_live_suite(
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    case_filter: str | None = None,
) -> EvalReport:
    """Run live evaluation against configured model and API providers."""
    cases = load_questions(questions_path)
    if case_filter:
        cases = [c for c in cases if case_filter in c.case_id]

    results: list[CaseResult] = []
    for case in cases:
        trace = asyncio.run(_run_live_case(case))
        results.append(evaluate_trace(case, trace))

    passed_count = sum(1 for r in results if r.passed)
    return EvalReport(
        mode="live",
        total=len(results),
        passed=passed_count,
        failed=len(results) - passed_count,
        results=results,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run AlphaMacro model evaluation suite."
    )
    parser.add_argument(
        "--mode",
        choices=("recorded", "live"),
        default="recorded",
        help="Evaluation execution mode (default: recorded).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to evaluation questions YAML.",
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        default=DEFAULT_RECORDINGS_PATH,
        help="Path to recorded traces YAML.",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Optional substring filter for case IDs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON evaluation report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.mode == "recorded":
        report = evaluate_recorded_suite(
            questions_path=args.questions,
            recordings_path=args.recordings,
            case_filter=args.case,
        )
    else:
        report = evaluate_live_suite(
            questions_path=args.questions,
            case_filter=args.case,
        )

    for res in report.results:
        status = "PASS" if res.passed else "FAIL"
        detail = f" ({'; '.join(res.reasons)})" if res.reasons else ""
        print(
            f"[{status}] {res.case_id}: cat={res.actual_category} "
            f"grounding={res.grounding_score:.2f}{detail}"
        )

    print(
        f"\nSummary ({report.mode}): {report.passed}/{report.total} passed, "
        f"{report.failed} failed."
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(asdict(report), indent=2),
            encoding="utf-8",
        )

    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
