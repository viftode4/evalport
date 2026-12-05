# LangChain AgentEvals trajectory round trip

This example turns two message-list trajectories into an EvalPort suite,
serializes and reloads the suite, and runs AgentEvals' strict trajectory
evaluator on both cases. The matching tool call scores 1.0 and the call
with changed arguments scores 0.0. Both documents are validated against
the repository's JSON Schemas. Evaluation runs locally without a model
or API key.

From the repository root, in a Python virtual environment:

```sh
python -m pip install -r examples/langchain-agentevals/requirements.txt
python examples/langchain-agentevals/roundtrip.py
```

The example writes the ResultSet to stdout. To save both documents, use a
new path for the suite:

```sh
python examples/langchain-agentevals/roundtrip.py --suite-out suite.json > results.json
```

The suite stores JSON text in
the portable test-case fields and retains the structured messages under
`metadata.langchain_agentevals` for direct use as evaluator inputs.
Results use the evaluator's key to link to the suite's grader and preserve
the Boolean verdict alongside its numeric score. When present, evaluator
metadata and source run IDs are stored under the grader result's
`metadata.langchain_agentevals`. The example reloads the serialized
ResultSet and reconstructs the native evaluator results to check the
round trip.

This example covers strict message-list matching. The broader proposal
also covers graph trajectories and other evaluator modes.
[LangChain AgentEvals proposal](https://github.com/langchain-ai/agentevals/issues/111)
