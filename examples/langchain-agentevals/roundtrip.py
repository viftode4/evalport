"""Offline LangChain AgentEvals trajectory interchange example."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentevals.trajectory.match import create_trajectory_match_evaluator
from jsonschema import Draft202012Validator
from referencing import Registry, Resource


NAMESPACE = "langchain_agentevals"
GRADER_TYPE = "custom"


def make_case(case_id, outputs, reference_outputs, grader_id):
    """Keep ordered messages and tool-call payloads in namespaced metadata."""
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
    if grader_id not in case["graders"] or not isinstance(score, bool):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-out", type=Path, help="Write the EvalSuite to this path")
    args = parser.parse_args()

    evaluator_options = {"trajectory_match_mode": "strict"}
    evaluator = create_trajectory_match_evaluator(**evaluator_options)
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
    grader_id = evaluator(outputs=reference, reference_outputs=reference)["key"]
    suite = {
        "version": "1.0.0",
        "id": "trajectory-demo",
        "graders": [{
            "id": grader_id,
            "type": GRADER_TYPE,
            "params": {
                "handler": "agentevals.trajectory.match.create_trajectory_match_evaluator",
                "options": evaluator_options,
            },
        }],
        "test_cases": [
            make_case("matching-tool-call", reference, reference, grader_id),
            make_case("different-tool-argument", mismatch, reference, grader_id),
        ],
    }
    suite = json.loads(json.dumps(suite))
    validate(suite, "suite")
    evaluator = create_trajectory_match_evaluator(
        **suite["graders"][0]["params"]["options"]
    )
    assert evaluator_kwargs(suite["test_cases"][1]) == {
        "outputs": mismatch,
        "reference_outputs": reference,
    }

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
