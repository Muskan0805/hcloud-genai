"""Evaluate the system on the professor's test set (Part D).

    python evaluate.py --retrieval-only   # needs only EC2 + chroma_db (works before integration)
    python evaluate.py                    # full run through the whole multi-agent workflow

Writes eval_results.csv (one row per test) and prints a summary for the report.
"""
import argparse
import statistics

import pandas as pd

from retriever import retrieve

TEST_FILE = "test_set.csv"

DEPT = {"HR": "hr", "Finance": "finance", "IT Support": "it"}

# The phrase that must appear in the retrieved policy text for it to "contain the answer".
# Taken from the expected_behavior column and checked against the actual policy wording.
ANSWER_PHRASE = {
    "T01": "15 paid vacation days",
    "T02": "200 dollars per night",
    "T03": "VPN",
    "T04": "5 business days",
    "T05": "100 dollars per attendee",
    "T06": "self-service portal",
    "T07": "5 unused sick days",
    "T08": "0.61 dollars per kilometer",
    "T09": "printer is offline",
    "T10": "75 dollars",
    "T11": "over 25 dollars",
    "T12": "fines",
    # T13-T15 have no answer in the policies, so there is nothing to retrieve.
}


def retrieval_check(row, k):
    phrase = ANSWER_PHRASE.get(row.id)
    dept = DEPT.get(row.expected_department)
    if not phrase or not dept:
        return {"retrieval_top1": "n/a", f"retrieval_top{k}": "n/a"}
    docs = retrieve(row.request, dept, k=k)
    norm = lambda s: " ".join(s.lower().split())   # PDF text has line breaks mid-sentence
    hits = [norm(phrase) in norm(d["text"]) for d in docs]
    return {"retrieval_top1": bool(hits and hits[0]), f"retrieval_top{k}": any(hits)}


def get_status(state):
    report = state.get("final_report")
    if state.get("status"):
        return str(state["status"])
    if isinstance(report, dict) and report.get("status"):
        return str(report["status"])
    return ""


def routing_correct(row, state):
    """Scoring rules agreed for the report:
    T01-T12: category matches the expected department.
    'Needs clarification' rows: correct if the system asked a question.
    'Out of scope' rows: correct if flagged for human review (T15 must also go to HR).
    """
    category = str(state.get("category", "")).lower()
    status = get_status(state).lower()
    asked = bool(state.get("clarification_question")) or "clarif" in status
    review = bool(state.get("needs_human_review"))

    if row.expected_department in DEPT:
        return category == DEPT[row.expected_department]
    if row.expected_department == "Needs clarification":
        return asked
    if row.expected_department == "Out of scope":
        if "complaint" in row.request.lower():      # T15: route to HR AND flag
            return category == "hr" and review
        return review
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--k", type=int, default=4, help="chunks retrieved per request (match the agents)")
    args = ap.parse_args()

    tests = pd.read_csv(TEST_FILE)
    rows = []

    if not args.retrieval_only:
        import pipeline
        print(f"Pipeline mode: {pipeline.MODE}\n")

    for row in tests.itertuples(index=False):
        result = {"id": row.id, "request": row.request, "expected": row.expected_department}
        result.update(retrieval_check(row, args.k))

        if not args.retrieval_only:
            try:
                state = pipeline.run(row.request)
                result.update(
                    predicted=state.get("category"),
                    status=get_status(state),
                    human_review=bool(state.get("needs_human_review")),
                    asked_clarification=bool(state.get("clarification_question")),
                    routing_correct=routing_correct(row, state),
                    seconds=state.get("elapsed_s"),
                )
            except Exception as e:
                result.update(predicted="ERROR", status=f"{type(e).__name__}: {e}", routing_correct=False)

        rows.append(result)
        print(f"{row.id}  {str(result.get('predicted', '')):<9} "
              f"{'✓' if result.get('routing_correct') else ('✗' if 'routing_correct' in result else ' ')}  "
              f"top1={result['retrieval_top1']}  {row.request[:55]}")

    df = pd.DataFrame(rows)
    df.to_csv("eval_results.csv", index=False)

    print("\n================ SUMMARY ================")
    scored = df[df["retrieval_top1"] != "n/a"]
    kcol = f"retrieval_top{args.k}"
    print(f"Retrieval, answer in top-1 chunk : {scored['retrieval_top1'].sum()}/{len(scored)} "
          f"({100 * scored['retrieval_top1'].mean():.0f}%)")
    print(f"Retrieval, answer in top-{args.k} chunks: {scored[kcol].sum()}/{len(scored)} "
          f"({100 * scored[kcol].mean():.0f}%)")

    if not args.retrieval_only:
        print(f"Routing accuracy (all 15)        : {df['routing_correct'].sum()}/{len(df)} "
              f"({100 * df['routing_correct'].mean():.0f}%)")
        core = df[df["expected"].isin(DEPT)]
        print(f"Routing accuracy (T01-T12)       : {core['routing_correct'].sum()}/{len(core)} "
              f"({100 * core['routing_correct'].mean():.0f}%)")
        times = [t for t in df.get("seconds", []) if isinstance(t, (int, float))]
        if times:
            print(f"Response time                    : median {statistics.median(times):.1f} s, "
                  f"min {min(times):.1f} s, max {max(times):.1f} s")
    print("\nSaved: eval_results.csv")


if __name__ == "__main__":
    main()
