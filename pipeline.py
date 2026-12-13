"""The ONE place where Part D (app + evaluation) connects to Parts B + C (the agents and the graph).

app.py and evaluate.py only ever call run(). They never import the agents directly.
So integration = making sure the import below finds your partner's compiled graph.

If graph.py doesn't exist yet, run() falls back to a STUB: keyword routing plus the
real retriever, no LLM. That keeps the app usable while the agents are being built.
"""
import time

# ---------------------------------------------------------------------------
# INTEGRATION POINT: if the partner's file or variable has a different name,
# change only these lines. e.g. `from workflow import app as graph`
# ---------------------------------------------------------------------------
try:
    from graph import graph  # a compiled LangGraph: StateGraph(...).compile()
    MODE = "live"
except ModuleNotFoundError as e:
    if e.name != "graph":      # graph.py exists but something IT imports is missing:
        raise                  # show that real error instead of silently using the stub
    graph = None
    MODE = "stub"

# Friendly labels for the progress panel. Unknown node names are shown as-is.
STEP_LABELS = {
    "supervisor": "Supervisor classified the request",
    "classify": "Supervisor classified the request",
    "hr": "HR agent checked HR policy",
    "hr_agent": "HR agent checked HR policy",
    "finance": "Finance agent checked travel and expense policy",
    "finance_agent": "Finance agent checked travel and expense policy",
    "it": "IT agent checked the IT support guide",
    "it_agent": "IT agent checked the IT support guide",
    "hr_crosscheck": "HR cross-check for travel eligibility",
    "hr_cross_check": "HR cross-check for travel eligibility",
    "consolidate": "Supervisor consolidated the findings",
    "clarify": "Supervisor needs more information",
    "clarification": "Supervisor needs more information",
    "human_review": "Flagged for human review",
}


def label_for(node: str) -> str:
    return STEP_LABELS.get(node, node.replace("_", " ").capitalize())


def run(user_request: str, clarification_rounds: int = 0, on_step=None) -> dict:
    """Run one request through the system and return the final shared state.

    on_step(node_name, state) is called after every graph step, so the app can
    show live progress. clarification_rounds lets the graph enforce its loop cap.
    """
    state = {"user_request": user_request, "clarification_rounds": clarification_rounds}
    start = time.time()

    if graph is not None:
        # stream_mode="updates" yields {node_name: changes} after each node finishes.
        # We merge the changes ourselves so we always hold the full latest state.
        for update in graph.stream(state, stream_mode="updates"):
            for node, changes in update.items():
                if isinstance(changes, dict):
                    state.update(changes)
                if on_step:
                    on_step(node, state)
    else:
        state = _stub(state, on_step)

    state["elapsed_s"] = round(time.time() - start, 1)
    state["mode"] = MODE
    return state


# ---------------------------------------------------------------------------
# STUB: only used until the real graph is connected. Clearly labelled in the UI.
# ---------------------------------------------------------------------------
_KEYWORDS = {
    "it": ["vpn", "password", "printer", "email", "log in", "login", "locked", "wifi", "laptop", "software"],
    "finance": ["claim", "reimburs", "hotel", "receipt", "mileage", "expense", "meal", "taxi", "dollar", "purchase"],
    "hr": ["vacation", "sick", "onboard", "contractor", "parental", "benefit", "leave", "complaint", "manager"],
}


def _stub(state, on_step):
    from retriever import retrieve

    text = state["user_request"].lower()
    scores = {d: sum(k in text for k in kws) for d, kws in _KEYWORDS.items()}
    best = max(scores, key=scores.get)
    category = best if scores[best] > 0 else "unclear"
    state.update(category=category, assigned_agent=category)
    if on_step:
        on_step("supervisor", state)

    if category == "unclear":
        if state["clarification_rounds"] >= 2:
            state.update(needs_human_review=True, status="Pending review",
                         final_report={"recommendation": "Still unclear after two questions. Sent to a human.",
                                       "status": "Pending review"})
        else:
            state.update(status="Needs clarification",
                         clarification_question="Could you tell me which department this is about, "
                                                "and the specific amount, date, or problem?")
        if on_step:
            on_step("clarify", state)
        return state

    docs = retrieve(state["user_request"], category, k=2)
    state["retrieved_docs"] = docs
    if on_step:
        on_step(category, state)

    state.update(
        needs_human_review=not docs,
        status="Pending review",
        final_report={
            "breakdown": [],
            "references": sorted({d["source"] for d in docs}),
            "recommendation": "STUB MODE: no LLM analysis yet. The most relevant policy text is shown "
                              "under Sources. A human should confirm.",
            "status": "Pending review",
        },
    )
    if on_step:
        on_step("consolidate", state)
    return state
