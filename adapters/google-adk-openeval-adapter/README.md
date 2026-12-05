# Google ADK and agentevals EvalSet adapter

Export a static [Google ADK EvalSet](https://github.com/google/adk-python/blob/main/src/google/adk/evaluation/eval_set.py),
including [agentevals golden datasets](https://github.com/agentevals-dev/agentevals/blob/main/docs/eval-set-format.md),
to an EvalPort EvalSuite. Conversion is offline and accepts decoded JSON or an ADK
`EvalSet` object.

From this directory, install with `pip install -e .`. The `adk` extra adds Google
ADK if you want to load or validate typed models.

```python
import json
from pathlib import Path

from google_adk_openeval_adapter import from_openeval, to_openeval

source = json.loads(Path("golden.evalset.json").read_text())
suite = to_openeval(source)
Path("golden.evalport.json").write_text(json.dumps(suite, indent=2))

restored = from_openeval(suite)
assert restored == source
```

Each EvalCase becomes one TestCase with its user prompts in order. The terminal
expected response becomes `expected_output`, and expected tool names are listed
in turn order from ADK's tool-use lists or invocation events. The default
`human` grader marks cases for review. Supply an EvalPort grader object as
`grader=` to choose another grading rule. For decoded JSON, the older agentevals
examples using `case_id` and `agent_content` are also supported.

The exported suite includes the source fields under `metadata.google_adk`.
These fields retain per-turn golden responses, tool arguments and responses,
session state, rubrics, and multipart content. Review this metadata before
sharing a suite. The reverse conversion restores those fields, so edits to the
portable prompt and response fields do not change the restored ADK data. Keep
source metadata intact if you want to convert back.

Simulated conversations, empty datasets and user turns without usable text
raise an error. Portable fields carry text and tool names only. Export run
scores separately as a ResultSet.

## Export an agentevals run

Pass the metric names you configured in agentevals when exporting the suite,
then pass the runner's typed `RunResult` to the ResultSet exporter.

```python
from google_adk_openeval_adapter import run_to_openeval, to_openeval

suite = to_openeval(eval_set, metric_names=["tool_trajectory_avg_score"])
result_set = run_to_openeval(run_result, suite, started_at=run_started_at)
```

Supply the run's actual RFC 3339 start time and, if its model has no run ID,
pass `run_id` explicitly. The runner must expose `TraceResult.eval_case_id`.
Every trace must match an exported case and every observed metric needs a
corresponding grader. Missing or unevaluated metrics have a null score. A case
passes when it has at least one scored grader and every scored grader passes.
Cases without scores are marked unscored. Repeated cases receive one-based
attempts in runner result order.
Trace and metric metadata retain the original identifiers, statuses and details.
