"""The ONE place where Part D (app + evaluation) connects to Parts B + C (the agents and the graph).

app.py and evaluate.py only ever call run(). This file:
  1. builds the multi-agent workflow from person-b/,
  2. streams each step so the app can show live progress,
  3. translates the workflow's state into the fields the app and evaluation read,
  4. caps the clarification loop at 2 rounds.

If person-b/ is missing, run() falls back to a STUB (keyword routing + real retriever, no LLM).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PERSON_B = ROOT / "person-b"
for p in (ROOT, PERSON_B):                 # person-b's code imports `graph`, `agents`, `retrieval`
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from retriever import retrieve            # Part A retriever, used to show the agents' sources

MAX_CLARIFICATION_ROUNDS = 2

if (PERSON_B / "graph" / "workflow.py").exists():
    from graph.workflow import build_workflow
    graph = build_workflow()
    MODE = "live"
else:
    graph = None
    MODE = "stub"

# Friendly labels for the progress panel. Unknown node names are shown as-is.
STEP_LABELS = {
    "supervisor": "Supervisor classified the request",
    "hr": "HR agent checked the HR policy",
    "finance": "Finance agent checked the travel and expense policies",
    "it": "IT agent checked the IT support guide",
    "multi": "Several specialist agents answered their parts",
    "finance_hr_crosscheck": "Finance answered, HR cross-checked travel eligibility",
    "consolidation": "Supervisor consolidated the findings",
    "clarification": "Supervisor needs more information",
    "human_review": "Flagged for human review",
    "unknown": "No policy covers this request",
}
AGENT_NODES = {"hr", "finance", "it", "multi", "finance_hr_crosscheck"}


def label_for(node: str) -> str:
    return STEP_LABELS.get(node, node.replace("_", " ").capitalize())


def _translate(raw: dict, rounds: int, visited: set) -> dict:
    """Map the workflow's own state (person-b/graph/schemas.py) onto the fields app.py reads."""
    department = str(raw.get("department", "UNKNOWN")).upper()
    departments = [d.lower() for d in raw.get("departments", [])]
    asks = bool(raw.get("needs_clarification"))
    # Flag for a person if the Supervisor said so, or if the graph ended at "unknown" (no policy covers it).
    review = bool(raw.get("human_review_required")) or "unknown" in visited

    if department == "MULTI":
        category = "+".join(departments) or "multi"
    elif department == "UNKNOWN":
        category = "unclear" if asks else "unknown"
    else:
        category = department.lower()

    state = {
        "user_request": raw.get("question", ""),
        "category": category,
        "assigned_agent": raw.get("assigned_agent") or category,
        "reason": raw.get("reason", ""),
        "agent_findings": raw.get("agent_findings", []),
        "missing_info": raw.get("missing_info", []),
        "clarification_rounds": rounds,
        "needs_human_review": review,
        "clarification_question": raw.get("clarification_question", "") if asks else "",
    }

    if asks:
        state["status"] = "Needs clarification"
    elif review:
        state["status"] = "Pending review"
        state["final_report"] = raw.get("answer") or "This request needs a person to review it."
    elif raw.get("final_report") or raw.get("answer"):
        state["status"] = "Answered"
        state["final_report"] = raw.get("final_report") or raw.get("answer")
    return state


def run(user_request: str, clarification_rounds: int = 0, on_step=None) -> dict:
    """Run one request through the system and return the translated final state.

    on_step(node_name, state) is called after every graph step, for live progress.
    """
    start = time.time()

    if graph is None:
        state = _stub({"user_request": user_request, "clarification_rounds": clarification_rounds}, on_step)
        state["elapsed_s"] = round(time.time() - start, 1)
        state["mode"] = MODE
        return state

    raw = {"question": user_request, "clarification_count": clarification_rounds}
    visited = set()
    state = {}
    # stream_mode="updates" yields {node_name: changes} after each node finishes.
    for update in graph.stream(raw, stream_mode="updates"):
        for node, changes in update.items():
            visited.add(node)
            if isinstance(changes, dict):
                raw.update(changes)
            state = _translate(raw, clarification_rounds, visited)
            if on_step:
                on_step(node, state)

    # Clarification cap: after two unanswered rounds, stop asking and hand it to a person.
    if state.get("status") == "Needs clarification" and clarification_rounds >= MAX_CLARIFICATION_ROUNDS:
        state.update(
            status="Pending review", needs_human_review=True, clarification_question="",
            final_report="The request is still unclear after two clarification questions, "
                         "so it has been sent to a person for review.",
        )
        if on_step:
            on_step("human_review", state)

    # Show the policy text the agents used. The agents search with the same question, department
    # and k=4 against the same Chroma collection, so this returns the same chunks they read.
    if visited & AGENT_NODES:
        depts = [d for d in state["category"].split("+") if d in ("hr", "finance", "it")]
        state["retrieved_docs"] = [doc for d in depts for doc in retrieve(user_request, d, k=4)]

    state["elapsed_s"] = round(time.time() - start, 1)
    state["mode"] = MODE
    return state


# ---------------------------------------------------------------------------
# STUB: only used if person-b/ is missing. Clearly labelled in the UI.
# ---------------------------------------------------------------------------
_KEYWORDS = {
    "it": ["vpn", "password", "printer", "email", "log in", "login", "locked", "wifi", "laptop", "software"],
    "finance": ["claim", "reimburs", "hotel", "receipt", "mileage", "expense", "meal", "taxi", "dollar", "purchase"],
    "hr": ["vacation", "sick", "onboard", "contractor", "parental", "benefit", "leave", "complaint", "manager"],
}


def _stub(state, on_step):
    text = state["user_request"].lower()
    scores = {d: sum(k in text for k in kws) for d, kws in _KEYWORDS.items()}
    best = max(scores, key=scores.get)
    category = best if scores[best] > 0 else "unclear"
    state.update(category=category, assigned_agent=category)
    if on_step:
        on_step("supervisor", state)

    if category == "unclear":
        if state["clarification_rounds"] >= MAX_CLARIFICATION_ROUNDS:
            state.update(needs_human_review=True, status="Pending review",
                         final_report="Still unclear after two questions. Sent to a human.")
        else:
            state.update(status="Needs clarification",
                         clarification_question="Could you tell me which department this is about, "
                                                "and the specific amount, date, or problem?")
        if on_step:
            on_step("clarification", state)
        return state

    docs = retrieve(state["user_request"], category, k=2)
    state.update(retrieved_docs=docs, needs_human_review=not docs, status="Pending review",
                 final_report="STUB MODE: no LLM analysis yet. The most relevant policy text is shown "
                              "under Sources. A human should confirm.")
    if on_step:
        on_step(category, state)
        on_step("consolidation", state)
    return state
