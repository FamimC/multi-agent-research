# Multi-Agent Research Pipeline (LangGraph)

A small team of AI agents that researches a question together, with a focus
on **what happens when one of them fails**.

- A **planner** splits the question into sub-questions.
- Several **workers** research the sub-questions **in parallel**.
- A **judge** scores every answer and sends weak ones back with feedback.
- A **synthesizer** writes the final report, and states clearly which parts
  are missing and why.

Most multi-agent demos only show the happy path. This one includes a fake
model that can crash, hang or give bad answers on purpose, so you can watch
every recovery path run.

## The graph

```mermaid
graph TD;
    START([start]) --> planner
    planner -. "one Send per sub-task (parallel)" .-> worker
    worker --> judge
    judge -. "rejected: retry with feedback" .-> worker
    judge -. "all passed, or out of rounds" .-> synthesizer
    synthesizer --> END([end])
```

Built with LangGraph's `StateGraph`. The planner fans out with `Send`, so every
worker starts in the same step and runs at the same time; the judge waits for
all of them. Parallel results are merged safely with a list reducer
(`Annotated[list, operator.add]`), so no worker overwrites another.

## How failures are handled

| What goes wrong | What the pipeline does |
|---|---|
| A model call errors (network blip, rate limit) | Retries up to 3 times with exponential backoff (0.5s, 1s, 2s) |
| A model call hangs | Abandons it after the timeout and retries |
| A worker fails every retry | Marks that section as failed and carries on; the other workers' results are kept |
| A worker's answer is weak | The judge rejects it with specific feedback; the worker gets one more round with that feedback |
| An answer is still weak after the last round | Stops retrying (no endless loops) and lists it under "Not completed" |
| The judge returns something that is not valid JSON | A simple rule-based check takes over for that answer |
| The planner returns an unusable plan | Falls back to researching the whole question as one task |
| The summary call fails | The report is still built from the completed sections |

Two design choices worth calling out:

- **Pass or fail is decided by code, not the model.** The judge returns a score
  from 1 to 5, and the code compares it to a pass mark. A model saying
  "pass: true" with a score of 2 cannot slip through.
- **The report is honest about gaps.** The coverage line and the "Not
  completed" section come from the run's real results, not from the model.

## See it run (no API key needed)

```bash
python -m research_agents.run --demo
```

This runs seven scenarios with the fake model. Example: worker 2 is down for
good and worker 1's first answer is weak:

```
$ python -m research_agents.run "Any question" --fake --fail 2:crash_always --fail 1:bad_once

  0.00s  [ok]     planner       split into 3 sub-tasks
  0.00s  [ok]     worker 1      round 1 answered after 1 try(s)
  0.00s  [retry]  worker 2      try 1 failed: RuntimeError: simulated crash: the worker's API call failed
  0.00s  [ok]     worker 3      round 1 answered after 1 try(s)
  0.20s  [retry]  worker 2      try 2 failed: RuntimeError: simulated crash: the worker's API call failed
  0.61s  [retry]  worker 2      try 3 failed: RuntimeError: simulated crash: the worker's API call failed
  0.61s  [FAIL]   worker 2      gave up after 3 tries
  0.61s  [back]   judge 1       score 1/5: Too vague. Give three concrete findings and note any uncertainty.
  0.61s  [skip]   judge 2       nothing to judge, worker failed
  0.61s  [pass]   judge 3       score 4/5: Specific and relevant.
  0.61s  [ok]     worker 1      round 2 answered after 1 try(s)
  0.61s  [pass]   judge 1       score 4/5: Specific and relevant.
  0.61s  [ok]     synthesizer   report written (2/3 sections)

**Coverage:** 2 of 3 sections passed review.
...
## Not completed
- **What are the key facts and current state of: Any question**: worker failed after 3 tries (...)
```

Inject your own failures with `--fail TARGET:FAULT`:

| Target | Faults |
|---|---|
| worker number (1, 2, 3) | `crash_once`, `crash_always`, `timeout_once`, `timeout_always`, `bad_once`, `bad_always` |
| `planner` | `broken` |
| `judge` | `broken` |

## Run it with Claude

```bash
python -m research_agents.run "How are heat pumps changing home heating in Ireland?"
```

Needs an Anthropic API key in `.env` (copy `.env.example`). The default model
is `claude-haiku-5-5`; change it with `ANTHROPIC_MODEL`. The Anthropic client's
own retries are switched off so that every retry happens in this code and
shows up in the timeline.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -e ".[dev]"
```

## Tests

```bash
pytest
```

18 tests, all using the fake model, covering the happy path, parallel
execution, every failure scenario, the cap on retry rounds, and the fallbacks.
They run on every push through GitHub Actions.

## Project structure

```
src/research_agents/
  state.py        the shared state and its reducers
  settings.py     retries, timeouts, rounds, pass mark
  reliability.py  retry with exponential backoff and timeouts
  llm.py          Claude client, and the fake model with fault injection
  agents.py       planner, worker, judge, synthesizer, and routing
  graph.py        wires the agents into a LangGraph graph
  run.py          command line, demo scenarios and timeline output
tests/            unit and end-to-end tests (fake model)
```

## Limitations and next steps

- Workers answer from the model's own knowledge; they have no web search, so
  facts can be out of date. Adding a search tool to the worker is the natural
  next step.
- A timed-out call cannot be force-stopped in Python; it is abandoned and its
  result ignored, and the API client's own timeout drops the request.
- The judge is itself a model, so it can be wrong. A next step would be to
  check the judge against a small set of human-graded answers.

## License

MIT
