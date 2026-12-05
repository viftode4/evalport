"""Offline LangChain AgentEvals trajectory interchange example."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentevals.graph_trajectory.strict import graph_trajectory_strict_match
from agentevals.trajectory.match import create_trajectory_match_evaluator
from jsonschema import Draft202012Validator
from referencing import Registry, Resource


NAMESPACE = "langchain_agentevals"
GRADER_TYPE = "custom"
MESSAGE_HANDLER = "agentevals.trajectory.match.create_trajectory_match_evaluator"
GRAPH_HANDLER = "agentevals.graph_trajectory.strict.graph_trajectory_strict_match"


def make_case(case_id, outputs, reference_outputs, grader_id):
    """Keep native trajectory data in namespaced metadata."""
    native = {"outputs": outputs, "reference_outputs": reference_outputs}
    return {
        "id": case_id,
        "input": json.dumps(outputs, ensure_ascii=False, allow_nan=False),
        "expected_output": json.dumps(
            reference_outputs, ensure_ascii=False, allow_nan=False
        ),
        "graders": [grader_id],
        "metadata": {NAMESPACE: native},
    }


def evaluator_kwargs(case):
    native = case["metadata"][NAMESPACE]
    return {
        "outputs": native["outputs"],
        "reference_outputs": native["reference_outputs"],
    }


def strict_match_result(case, evaluator_result):
    """Convert the Boolean result of the deterministic strict evaluator."""
    grader_id = evaluator_result["key"]
    score = evaluator_result["score"]
    if case.get("graders") != [grader_id] or not isinstance(score, bool):
        raise ValueError("Expected a mapped grader and a Boolean strict-match score")

    grader_result = {
        "grader_id": grader_id,
        "type": GRADER_TYPE,
        "score": float(score),
        "passed": score,
    }
    comment = evaluator_result.get("comment")
    if comment is not None:
        grader_result["reason"] = comment
    provenance = {
        field: evaluator_result[field]
        for field in ("metadata", "source_run_id")
        if evaluator_result.get(field) is not None
    }
    if provenance:
        grader_result["metadata"] = {NAMESPACE: provenance}
    return {
        "test_case_id": case["id"],
        "grader_results": [grader_result],
        "passed": score,
    }


def recover_strict_match_result(grader_result):
    """Reconstruct the native result from an exported strict-match grade."""
    result = {"key": grader_result["grader_id"], "score": grader_result["passed"]}
    if "reason" in grader_result:
        result["comment"] = grader_result["reason"]
    result.update(grader_result.get("metadata", {}).get(NAMESPACE, {}))
    return result


def validate(document, name):
    schema_dir = Path(__file__).resolve().parents[2] / "schema"
    schemas = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in schema_dir.glob("*.json")
    }
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema))
        for schema in schemas.values()
    )
    Draft202012Validator(
        schemas[name], registry=registry, format_checker=Draft202012Validator.FORMAT_CHECKER
    ).validate(document)


def message_cases():
    user = {"role": "user", "content": "Check the weather in Berlin."}
    tool_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "weather", "arguments": '{"city":"Berlin"}'},
        }],
    }
    reference = [user, tool_call]
    mismatch = json.loads(json.dumps(reference))
    mismatch[1]["tool_calls"][0]["function"]["arguments"] = '{"city":"Paris"}'
    return reference, mismatch


def graph_cases():
    reference = {
        "inputs": [{"role": "user", "content": "Check the weather in Berlin."}],
        "results": [{"role": "assistant", "content": "Clear skies."}],
        "steps": [["plan"], ["weather"], ["respond"]],
    }
    mismatch = {**reference, "steps": [["plan"], ["respond"], ["weather"]]}
    return reference, mismatch


def build_demo_suite(graph):
    if graph:
        reference, mismatch = graph_cases()
        handler = GRAPH_HANDLER
        options = {}
        suite_id = "graph-trajectory-demo"
        case_ids = ("matching-graph-steps", "reordered-graph-steps")
        evaluator = graph_trajectory_strict_match
    else:
        reference, mismatch = message_cases()
        handler = MESSAGE_HANDLER
        options = {"trajectory_match_mode": "strict"}
        suite_id = "trajectory-demo"
        case_ids = ("matching-tool-call", "different-tool-argument")
        evaluator = create_trajectory_match_evaluator(**options)

    grader_id = evaluator(outputs=reference, reference_outputs=reference)["key"]
    return {
        "version": "1.0.0",
        "id": suite_id,
        "graders": [{
            "id": grader_id,
            "type": GRADER_TYPE,
            "params": {"handler": handler, "options": options},
        }],
        "test_cases": [
            make_case(case_ids[0], reference, reference, grader_id),
            make_case(case_ids[1], mismatch, reference, grader_id),
        ],
    }


def evaluator_from_suite(suite):
    if len(suite["graders"]) != 1 or suite["graders"][0]["type"] != GRADER_TYPE:
        raise ValueError("Expected exactly one custom AgentEvals grader")
    grader = suite["graders"][0]
    if any(case.get("graders") != [grader["id"]] for case in suite["test_cases"]):
        raise ValueError("Expected each test case to reference the suite's AgentEvals grader")
    params = grader.get("params", {})
    handler, options = params.get("handler"), params.get("options")
    if handler == MESSAGE_HANDLER and options == {"trajectory_match_mode": "strict"}:
        return create_trajectory_match_evaluator(**options)
    if handler == GRAPH_HANDLER and options == {}:
        return graph_trajectory_strict_match
    raise ValueError("Expected the strict AgentEvals message or graph evaluator")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-out", type=Path, help="Write the EvalSuite to this path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--suite-in", type=Path, help="Replay an exported EvalSuite")
    source.add_argument("--graph", action="store_true", help="Generate graph step cases")
    args = parser.parse_args()

    if args.suite_in is None:
        suite = json.loads(json.dumps(build_demo_suite(args.graph)))
    else:
        suite = json.loads(args.suite_in.read_text(encoding="utf-8"))
    validate(suite, "suite")
    evaluator = evaluator_from_suite(suite)

    started_at = datetime.now(timezone.utc).isoformat()
    native_results = [
        evaluator(**evaluator_kwargs(case))
        for case in suite["test_cases"]
    ]
    results = [
        strict_match_result(case, native_result)
        for case, native_result in zip(suite["test_cases"], native_results, strict=True)
    ]
    result_set = {
        "version": "1.0.0",
        "suite_id": suite["id"],
        "run_id": str(uuid4()),
        "started_at": started_at,
        "results": results,
    }
    serialized = json.dumps(result_set, indent=2, allow_nan=False)
    restored = json.loads(serialized)
    validate(restored, "resultset")
    if args.suite_in is None:
        assert [result["passed"] for result in restored["results"]] == [True, False]
    assert [
        recover_strict_match_result(result["grader_results"][0])
        for result in restored["results"]
    ] == [
        {key: value for key, value in native_result.items() if value is not None}
        for native_result in native_results
    ]
    if args.suite_out is not None:
        with args.suite_out.open("x", encoding="utf-8") as suite_file:
            json.dump(suite, suite_file, indent=2, allow_nan=False)
            suite_file.write("\n")
    print(serialized)


if __name__ == "__main__":
    main()
