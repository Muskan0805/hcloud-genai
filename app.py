"""HCloud Innovation request assistant: the employee-facing front end (Part D).

Run from the project folder (so chroma_db/ is found):
    streamlit run app.py
"""
import pandas as pd
import streamlit as st

import config
import pipeline

st.set_page_config(page_title="HCloud Request Assistant", page_icon="🏢", layout="wide")

# st.session_state survives Streamlit's reruns (every click reruns the whole script),
# so this is where the session history and any open clarification question live.
st.session_state.setdefault("history", [])
st.session_state.setdefault("pending", None)   # {"request", "question", "rounds"} while waiting for an answer
st.session_state.setdefault("last", None)      # the most recent final state, shown below the form

STATUS_STYLE = {
    "answered": ("success", "✅"),
    "approved": ("success", "✅"),
    "pending review": ("warning", "🕒"),
    "needs clarification": ("info", "❓"),
    "error": ("error", "⚠️"),
}


# ---------------------------------------------------------------- helpers
def status_of(state: dict) -> str:
    report = state.get("final_report") if isinstance(state.get("final_report"), dict) else {}
    if state.get("status"):
        return state["status"]
    if report.get("status"):
        return report["status"]
    if needs_clarification(state):
        return "Needs clarification"
    return "Pending review" if state.get("needs_human_review") else "Answered"


def needs_clarification(state: dict) -> bool:
    status = str(state.get("status", "")).lower()
    return "clarif" in status or (bool(state.get("clarification_question")) and not state.get("final_report"))


def as_doc(d):
    """Retrieved docs may be our retriever's dicts or LangChain Documents. Normalise both."""
    if isinstance(d, dict):
        return d
    meta = getattr(d, "metadata", {}) or {}
    return {"text": getattr(d, "page_content", str(d)), "source": meta.get("source", "?"),
            "department": meta.get("department", "?"), "score": None}


def show_status(status: str):
    kind, icon = STATUS_STYLE.get(status.lower(), ("info", "ℹ️"))
    getattr(st, kind)(f"{icon} **Status: {status}**")


def run_request(request: str, rounds: int):
    """Runs the pipeline inside a live progress panel and stores the result."""
    with st.status("Working on your request…", expanded=True) as box:
        def on_step(node, state):
            extra = ""
            if node in ("supervisor", "classify") and state.get("category"):
                extra = f" → **{state['category']}**"
            box.write(f"✔️ {pipeline.label_for(node)}{extra}")

        try:
            state = pipeline.run(request, clarification_rounds=rounds, on_step=on_step)
        except Exception as e:  # model timeout, EC2 unreachable, a bug in a node...
            box.update(label="Something went wrong", state="error")
            state = {"user_request": request, "status": "Error", "needs_human_review": True,
                     "error": f"{type(e).__name__}: {e}"}
        else:
            box.update(label=f"Done in {state.get('elapsed_s', '?')} s", state="complete", expanded=False)

    # Either open a clarification question, or record the finished request.
    if needs_clarification(state) and status_of(state) != "Error":
        st.session_state.pending = {
            "request": request,
            "question": state.get("clarification_question") or "Could you give a bit more detail?",
            "rounds": rounds + 1,
        }
    else:
        st.session_state.pending = None
    st.session_state.last = state
    st.session_state.history.append({
        "Request": request.split("\nAdditional details")[0],
        "Department": state.get("category", "-"),
        "Status": status_of(state),
        "Time (s)": state.get("elapsed_s", "-"),
    })


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🏢 HCloud Innovation")
    if pipeline.MODE == "stub":
        st.warning("STUB MODE: agents not connected yet (no graph.py). Routing is keyword-based.")
    else:
        st.success("Live: multi-agent workflow connected")
    st.caption(f"Model server: `{config.OLLAMA_URL}`")

    st.subheader("Session history")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history[::-1]), hide_index=True, width="stretch")
        if st.button("Clear history"):
            st.session_state.history, st.session_state.last, st.session_state.pending = [], None, None
            st.rerun()
    else:
        st.caption("No requests yet.")

# ---------------------------------------------------------------- main area
st.title("Employee Request Assistant")
st.caption("Ask an HR, Finance, or IT question. Answers come only from company policy, "
           "and every recommendation is reviewed by a person before it is final.")

pending = st.session_state.pending
if pending:
    st.info(f"❓ **{pending['question']}**")
    with st.form("clarify_form", clear_on_submit=True):
        answer = st.text_input("Your answer")
        c1, c2 = st.columns([1, 5])
        send = c1.form_submit_button("Send", type="primary")
        cancel = c2.form_submit_button("Start over")
    if cancel:
        st.session_state.pending = None
        st.rerun()
    if send and answer.strip():
        combined = f"{pending['request']}\nAdditional details from employee: {answer.strip()}"
        run_request(combined, pending["rounds"])
        st.rerun()
else:
    with st.form("request_form", clear_on_submit=True):
        request = st.text_area("Your request", height=100,
                               placeholder="e.g. Can I claim a 420 dollar hotel for a two-day trip?")
        submitted = st.form_submit_button("Submit", type="primary")
    if submitted and request.strip():
        run_request(request.strip(), 0)
        st.rerun()

# ---------------------------------------------------------------- result
state = st.session_state.last
if state:
    st.divider()
    st.subheader("Result")
    st.markdown(f"> {state['user_request']}")
    status = status_of(state)
    show_status(status)

    if state.get("error"):
        st.error(f"The request could not be completed and has been flagged for human review.\n\n`{state['error']}`")

    cols = st.columns(3)
    cols[0].metric("Department", str(state.get("category", "-")).upper())
    cols[1].metric("Human review", "Yes" if state.get("needs_human_review") else "No")
    cols[2].metric("Response time", f"{state.get('elapsed_s', '-')} s")

    report = state.get("final_report")
    if isinstance(report, str) and report.strip():
        st.markdown("#### Report")
        st.markdown(report.replace("\n", "  \n"))   # keep the agents' line breaks
    elif isinstance(report, dict):
        rec = report.get("recommendation") or report.get("answer") or report.get("summary")
        if rec:
            st.markdown("#### Recommendation")
            st.markdown(rec)

        breakdown = report.get("breakdown")
        if breakdown:
            st.markdown("#### Breakdown")
            if isinstance(breakdown, list) and all(isinstance(b, dict) for b in breakdown):
                st.dataframe(pd.DataFrame(breakdown), hide_index=True, width="stretch")
            elif isinstance(breakdown, list):
                st.markdown("\n".join(f"- {b}" for b in breakdown))
            else:
                st.markdown(str(breakdown))

        refs = report.get("references") or report.get("policy_references") or []
        if refs:
            st.markdown("#### Policy references")
            st.markdown("\n".join(f"- {r}" for r in (refs if isinstance(refs, list) else [refs])))

    docs = [as_doc(d) for d in (state.get("retrieved_docs") or [])]
    with st.expander(f"📄 Policy sources retrieved ({len(docs)})", expanded=not report):
        if not docs:
            st.caption("No policy text was retrieved for this request.")
        for d in docs:
            score = f" · distance {d['score']:.3f}" if isinstance(d.get("score"), (int, float)) else ""
            st.markdown(f"**{d.get('source', '?')}** · {d.get('department', '?')}{score}")
            st.text(d.get("text", ""))

    if state.get("agent_findings"):
        with st.expander("🔎 Agent findings (raw)"):
            st.json(state["agent_findings"])
