# Integrating Parts B + C with Part D

Part D (`app.py`, `evaluate.py`) talks to the agents through **one function**: `pipeline.run()`.
Integration means making `pipeline.py` find the compiled LangGraph.

## What pipeline.py expects

A file `graph.py` in the project folder with a compiled graph in a variable called `graph`:

```python
graph = workflow.compile()   # StateGraph(...).compile()
```

Different file or variable name? Edit only the import at the top of `pipeline.py`, e.g.
`from workflow import app as graph`.

The graph is started with: `{"user_request": "...", "clarification_rounds": 0}`

## State fields the app reads (all optional, app won't crash if one is missing)

| Field | Type | Used for |
|---|---|---|
| `category` | `"hr" / "finance" / "it" / "unclear"` (lowercase) | Department shown + routing accuracy |
| `retrieved_docs` | list of dicts from `retrieve()` | "Policy sources" panel |
| `agent_findings` | anything JSON-like | "Agent findings" panel |
| `needs_human_review` | bool | Human review flag + T14/T15 scoring |
| `clarification_question` | str | Shown to employee; they answer, request re-runs |
| `status` | `"Answered" / "Pending review" / "Needs clarification" / "Error"` | Status badge |
| `final_report` | dict: `recommendation`, `breakdown` (list of dicts), `references` (list), `status` (or a plain string) | Report section |

## Clarification loop

When the graph ends with a `clarification_question` (and no `final_report`), the app asks the
employee, then calls `run()` again with:
- `user_request` = original request + `"\nAdditional details from employee: <answer>"`
- `clarification_rounds` = previous + 1

So the graph's loop cap is: if `clarification_rounds >= 2`, stop asking and set `needs_human_review`.

## Progress panel

Node names show up as steps. Names like `supervisor`, `hr`, `finance`, `it`, `hr_crosscheck`,
`consolidate`, `clarify` get friendly labels (see `STEP_LABELS` in pipeline.py; add yours there).

## Check it

```bash
python -c "import pipeline; print(pipeline.MODE)"   # must print: live
python evaluate.py                                  # all 15 tests, writes eval_results.csv
streamlit run app.py
```
