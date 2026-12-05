"""Convert static Google ADK and agentevals golden datasets to EvalPort."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any, Protocol

from openeval.types import OPENEVAL_VERSION
from openeval.validate import validate_result_set, validate_suite

__all__ = ["to_openeval", "from_openeval", "run_to_openeval"]

_SOURCE_KEY = "google_adk"


class _JsonModel(Protocol):
    def model_dump(self, *, mode: str, exclude_unset: bool) -> dict[str, Any]: ...


def _text(content: dict[str, Any] | None) -> str:
    return "\n".join(
        text
        for part in (content or {}).get("parts", []) or []
        if isinstance(text := part.get("text"), str)
        and not part.get("thought")
    )


def _case_id(case: dict[str, Any]) -> str:
    case_id = case.get("eval_id", case.get("case_id"))
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("Google ADK case is missing a nonempty eval_id or case_id")
    return case_id


def _tool_names(turn: dict[str, Any]) -> list[str]:
    intermediate = turn.get("intermediate_data") or {}
    calls = intermediate.get("tool_uses") or [
        part["function_call"]
        for event in intermediate.get("invocation_events") or []
        for part in (event.get("content") or {}).get("parts") or []
        if part.get("function_call")
    ]
    return [call["name"] for call in calls if call.get("name")]


def to_openeval(
    eval_set: dict[str, Any] | _JsonModel,
    *,
    grader: dict[str, Any] | None = None,
    metric_names: list[str] | None = None,
) -> dict[str, Any]:
    """Export a decoded EvalSet JSON object or a Google ADK EvalSet model."""
    source = (
        eval_set
        if isinstance(eval_set, dict)
        else eval_set.model_dump(mode="json", exclude_unset=True)
    )
    if metric_names is None:
        graders = [grader if grader is not None else {"id": "review", "type": "human", "params": {}}]
    else:
        if grader is not None or not metric_names or len(set(metric_names)) != len(metric_names):
            raise ValueError("Provide either one grader or a nonempty list of unique metric names")
        graders = [
            {"id": name, "type": "custom", "params": {"handler": "agentevals"}}
            for name in metric_names
        ]

    cases = source.get("eval_cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Google ADK EvalSet must contain at least one eval case")

    test_cases: list[dict[str, Any]] = []
    for case in cases:
        case_id = _case_id(case)
        conversation = case.get("conversation")
        if not conversation or case.get("conversation_scenario") is not None:
            raise ValueError(f"{case_id!r} requires a nonempty static conversation")

        prompts = [_text(turn.get("user_content")) for turn in conversation]
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError(f"{case_id!r} contains a user turn without usable text")

        test_case: dict[str, Any] = {
            "id": case_id,
            "input": prompts[0] if len(prompts) == 1 else prompts,
            "graders": [item["id"] for item in graders],
            "metadata": {_SOURCE_KEY: deepcopy(case)},
        }
        terminal = conversation[-1]
        expected_text = _text(terminal.get("final_response", terminal.get("agent_content")))
        if expected_text:
            test_case["expected_output"] = expected_text

        expected_tools = [name for turn in conversation for name in _tool_names(turn)]
        if expected_tools:
            test_case["expected_tools"] = expected_tools
        test_cases.append(test_case)

    suite = {
        "version": OPENEVAL_VERSION,
        "id": source["eval_set_id"],
        "test_cases": test_cases,
        "graders": deepcopy(graders),
        "metadata": {
            _SOURCE_KEY: {
                key: deepcopy(value)
                for key, value in source.items()
                if key != "eval_cases"
            }
        },
    }
    for field in ("name", "description"):
        if source.get(field) is not None:
            suite[field] = source[field]

    _validate(suite)
    return suite


def from_openeval(suite: dict[str, Any]) -> dict[str, Any]:
    """Recover ADK JSON from an exported suite with its source metadata intact."""
    _validate(suite)
    header = suite.get("metadata", {}).get(_SOURCE_KEY)
    if not isinstance(header, dict) or header.get("eval_set_id") != suite["id"]:
        raise ValueError("Suite is missing matching Google ADK source metadata")

    cases = []
    for test_case in suite.get("test_cases", []):
        case = test_case.get("metadata", {}).get(_SOURCE_KEY)
        if not isinstance(case, dict) or case.get("eval_id", case.get("case_id")) != test_case["id"]:
            raise ValueError(
                f"Test case {test_case['id']!r} is missing matching Google ADK source metadata"
            )
        cases.append(deepcopy(case))
    if not cases:
        raise ValueError("Suite must contain inline Google ADK test cases")
    return {**deepcopy(header), "eval_cases": cases}


def _validate(suite: dict[str, Any]) -> None:
    result = validate_suite(suite)
    if not result.valid:
        details = "; ".join(
            f"{error['path']} {error['message']}" for error in result.errors
        )
        raise ValueError(f"Invalid EvalPort suite: {details}")


def run_to_openeval(
    run: _JsonModel,
    suite: dict[str, Any],
    *,
    started_at: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Export a typed agentevals RunResult against a suite with native graders."""
    _validate(suite)
    source = run.model_dump(mode="json", exclude_unset=False)
    traces = source["trace_results"]
    totals = Counter(trace.get("eval_case_id") for trace in traces)
    attempts: Counter[str] = Counter()
    cases = {case["id"]: case["graders"] for case in suite["test_cases"]}
    native_graders = {
        grader["id"]
        for grader in suite.get("graders", [])
        if grader["type"] == "custom" and grader.get("params", {}).get("handler") == "agentevals"
    }
    results = []
    for trace in traces:
        case_id = trace.get("eval_case_id")
        if case_id not in cases:
            raise ValueError(f"Trace {trace['trace_id']!r} has no matching case in the suite")

        metrics = {metric["metric_name"]: metric for metric in trace["metric_results"]}
        if len(metrics) != len(trace["metric_results"]):
            raise ValueError(f"Trace {trace['trace_id']!r} contains duplicate metrics")
        case_graders = cases[case_id]
        if any(not isinstance(name, str) or name not in native_graders for name in case_graders):
            raise ValueError(f"Case {case_id!r} requires agentevals grader references")
        if not metrics.keys() <= set(case_graders):
            raise ValueError(f"Trace {trace['trace_id']!r} contains metrics without native graders")

        grader_results = [
            _metric_to_openeval(name, metrics.get(name)) for name in case_graders
        ]
        scored_graders = [item for item in grader_results if item["score"] is not None]
        result = {
            "test_case_id": case_id,
            "passed": bool(scored_graders) and all(item["passed"] for item in scored_graders),
            "grader_results": grader_results,
            "metadata": {
                "agentevals": {
                    key: value for key, value in trace.items() if key != "metric_results"
                }
            },
        }
        if not scored_graders:
            result["metadata"]["openeval.aggregation_status"] = "unscored"
        if totals[case_id] > 1:
            attempts[case_id] += 1
            result["attempt"] = attempts[case_id]
        results.append(result)

    run_metadata = {"errors": source["errors"]}
    if source.get("performance_metrics") is not None:
        run_metadata["performance_metrics"] = source["performance_metrics"]

    document = {
        "version": OPENEVAL_VERSION,
        "suite_id": suite["id"],
        "run_id": source["run_id"] if run_id is None else run_id,
        "started_at": started_at,
        "results": results,
        "metadata": {"agentevals": run_metadata},
    }
    validation = validate_result_set(document)
    if not validation.valid:
        details = "; ".join(
            f"{error['path']} {error['message']}" for error in validation.errors
        )
        raise ValueError(f"Invalid EvalPort ResultSet: {details}")
    return document


def _metric_to_openeval(name: str, metric: dict[str, Any] | None) -> dict[str, Any]:
    result = {"grader_id": name, "type": "custom", "score": None, "passed": False}
    if metric is not None:
        if metric["eval_status"] in {"PASSED", "FAILED"} and not metric["error"]:
            result["score"] = metric["score"]
            result["passed"] = metric["score"] is not None and metric["eval_status"] == "PASSED"
        if metric["error"]:
            result["reason"] = metric["error"]
        result["metadata"] = {"agentevals": metric}
    return result
