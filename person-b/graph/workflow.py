from langgraph.graph import StateGraph, START, END

from graph.schemas import AssistantState
from graph.supervisor import classify_question

from agents.hr_agent import ask_hr_agent
from agents.finance_agent import ask_finance_agent
from agents.it_agent import ask_it_agent


VALID_DEPARTMENTS = {"HR", "FINANCE", "IT", "MULTI", "UNKNOWN"}


def _safe_agent_call(agent_function, question: str, department: str) -> str:
    """Run a specialist agent without allowing one failure to crash the graph."""
    try:
        answer = agent_function(question)

        if not isinstance(answer, str) or not answer.strip():
            return (
                f"{department} assistant could not find a usable answer. "
                "The available policy information may not cover this request."
            )

        return answer.strip()

    except Exception:
        return (
            f"The {department} assistant is temporarily unavailable because "
            "of a model or connection error. Please try again later or contact "
            f"the {department} team."
        )


def supervisor_node(state: AssistantState):
    try:
        decision = classify_question(state.question)

        if decision.department not in VALID_DEPARTMENTS:
            return {
                "department": "UNKNOWN",
                "departments": [],
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": False,
                "reason": "SUPERVISOR_ERROR: Invalid department classification.",
                "answer": ""
            }

        departments = []

        if decision.department == "MULTI":
            question_lower = state.question.lower()

            finance_hr = (
                any(word in question_lower for word in [
                    "travel", "trip", "business travel"
                ])
                and any(word in question_lower for word in [
                    "eligible", "eligibility", "allowed to travel",
                    "authorized to travel"
                ])
                and any(word in question_lower for word in [
                    "expense", "expenses", "claim", "reimbursement",
                    "reimburse"
                ])
            )

            finance_hr_general = (
                any(word in question_lower for word in [
                    "expense", "expenses", "reimbursement", "claim"
                ])
                and any(word in question_lower for word in [
                    "vacation", "annual leave", "paid leave"
                ])
            )

            hr_it = (
                "onboarding" in question_lower
                and any(word in question_lower for word in [
                    "computer", "account", "equipment", "it", "laptop"
                ])
            )

            if finance_hr or finance_hr_general:
                departments = ["FINANCE", "HR"]
            elif hr_it:
                departments = ["HR", "IT"]
            else:
                return {
                    "department": "UNKNOWN",
                    "departments": [],
                    "needs_clarification": True,
                    "clarification_question": (
                        "Which departments do you need help from: "
                        "HR, Finance, or IT? Please describe both parts "
                        "of your request."
                    ),
                    "human_review_required": False,
                    "reason": "The MULTI request does not match a supported department combination.",
                    "answer": ""
                }

        elif decision.department in ["HR", "FINANCE", "IT"]:
            departments = [decision.department]

        return {
            "department": decision.department,
            "departments": departments,
            "needs_clarification": decision.needs_clarification,
            "clarification_question": decision.clarification_question,
            "human_review_required": decision.human_review_required,
            "reason": decision.reason,
            "answer": ""
        }

    except Exception:
        return {
            "department": "UNKNOWN",
            "departments": [],
            "needs_clarification": False,
            "clarification_question": "",
            "human_review_required": False,
            "reason": "SUPERVISOR_ERROR: The supervisor model is unavailable.",
            "answer": ""
        }


def hr_node(state: AssistantState):
    hr_answer = _safe_agent_call(
        ask_hr_agent,
        state.question,
        "HR"
    )

    return {
        "answer": hr_answer,
        "agent_findings": [
            {
                "department": "HR",
                "finding": hr_answer
            }
        ]
    }

def finance_node(state: AssistantState):
    finance_answer = _safe_agent_call(
        ask_finance_agent,
        state.question,
        "Finance"
    )

    return {
        "answer": finance_answer,
        "agent_findings": [
            {
                "department": "FINANCE",
                "finding": finance_answer
            }
        ]
    }

def it_node(state: AssistantState):
    it_answer = _safe_agent_call(
        ask_it_agent,
        state.question,
        "IT"
    )

    return {
        "answer": it_answer,
        "agent_findings": [
            {
                "department": "IT",
                "finding": it_answer
            }
        ]
    }

def multi_node(state: AssistantState):
    answers = []
    findings = []

    if "HR" in state.departments:
        hr_answer = _safe_agent_call(
            ask_hr_agent, state.question, "HR"
        )
        answers.append("HR Guidance:\n" + hr_answer)
        findings.append({
            "department": "HR",
            "finding": hr_answer
        })

    if "FINANCE" in state.departments:
        finance_answer = _safe_agent_call(
            ask_finance_agent, state.question, "Finance"
        )
        answers.append("Finance Guidance:\n" + finance_answer)
        findings.append({
            "department": "FINANCE",
            "finding": finance_answer
        })

    if "IT" in state.departments:
        it_answer = _safe_agent_call(
            ask_it_agent, state.question, "IT"
        )
        answers.append("IT Guidance:\n" + it_answer)
        findings.append({
            "department": "IT",
            "finding": it_answer
        })

    if not answers:
        return {
            "answer": (
                "I could not determine which departments should handle "
                "this request. Please provide more details."
            ),
            "agent_findings": []
        }

    return {
        "answer": "\n\n".join(answers),
        "agent_findings": findings
    }

def finance_hr_crosscheck_node(state: AssistantState):
    finance_question = (
        "What documentation and approval rules apply to claiming "
        "business travel expenses under the Expense and Travel Policies? "
        "Explain approval thresholds accurately. Do not describe an "
        "approval threshold as a reimbursement limit."
    )

    hr_question = (
        "Does the retrieved HR Policy establish whether this employee "
        "is eligible or authorized for company business travel? "
        "If the policy does not establish travel eligibility, state that clearly."
    )

    finance_answer = _safe_agent_call(
        ask_finance_agent, finance_question, "Finance"
    )
    hr_answer = _safe_agent_call(
        ask_hr_agent, hr_question, "HR"
    )

    return {
        "answer": (
            "Finance Guidance:\n"
            + finance_answer
            + "\n\nHR Policy Cross-check:\n"
            + hr_answer
        ),
        "agent_findings": [
            {
                "department": "FINANCE",
                "finding": finance_answer
            },
            {
                "department": "HR",
                "finding": hr_answer
            }
        ]
    }


def consolidation_node(state: AssistantState):
    findings = state.agent_findings or []
    missing_info = state.missing_info or []

    sections = []

    for item in findings:
        department = item.get("department", "Department")
        finding = (item.get("finding") or "").strip()

        if finding:
            display_department = {
                "HR": "HR",
                "FINANCE": "Finance",
                "IT": "IT"
            }.get(department, department)

            sections.append(
                f"{display_department} Guidance:\n{finding}"
            )

    if sections:
        final_answer = "\n\n".join(sections)
    else:
        final_answer = (
            "I could not find any specialist findings for this request. "
            "Please provide more information or contact the appropriate department."
        )

    if missing_info:
        missing_details = ", ".join(missing_info)

        final_answer += (
            "\n\nMissing Information:\n"
            f"The following information is needed: {missing_details}."
        )

    return {
        "answer": final_answer,
        "final_report": final_answer,
        "agent_findings": findings,
        "human_review_required": state.human_review_required,
        "missing_info": missing_info
    }


def clarification_node(state: AssistantState):
    question = state.clarification_question.strip()

    if not question:
        question = "Could you please provide more details about your request?"

    return {"answer": question}


def human_review_node(state: AssistantState):
    return {
        "answer": (
            "This request requires human review. "
            "The assistant cannot approve or decide this request."
        )
    }


def unknown_node(state: AssistantState):
    if state.reason.startswith("SUPERVISOR_ERROR:"):
        return {
            "answer": (
                "Sorry, the assistant could not classify your request because "
                "the supervisor model is temporarily unavailable or returned "
                "an invalid result. Please try again later."
            )
        }

    return {
        "answer": (
            "I could not identify an appropriate department "
            "for this request. Please provide more details "
            "or contact the appropriate support team."
        )
    }


def route_question(state: AssistantState):
    if state.needs_clarification:
        return "clarification"

    if state.human_review_required:
        return "human_review"

    if (
        state.department == "MULTI"
        and "FINANCE" in state.departments
        and "HR" in state.departments
        and any(word in state.question.lower() for word in [
            "eligible", "eligibility", "allowed to travel",
            "authorized to travel"
        ])
    ):
        return "finance_hr_crosscheck"

    routes = {
        "HR": "hr",
        "FINANCE": "finance",
        "IT": "it",
        "MULTI": "multi",
        "UNKNOWN": "unknown"
    }

    return routes.get(state.department, "unknown")


def build_workflow():
    builder = StateGraph(AssistantState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("hr", hr_node)
    builder.add_node("finance", finance_node)
    builder.add_node("it", it_node)
    builder.add_node("multi", multi_node)
    builder.add_node("finance_hr_crosscheck", finance_hr_crosscheck_node)
    builder.add_node("consolidation", consolidation_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("unknown", unknown_node)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_question,
        {
            "hr": "hr",
            "finance": "finance",
            "it": "it",
            "multi": "multi",
            "finance_hr_crosscheck": "finance_hr_crosscheck",
            "clarification": "clarification",
            "human_review": "human_review",
            "unknown": "unknown"
        }
    )

    builder.add_edge("hr", "consolidation")
    builder.add_edge("finance", "consolidation")
    builder.add_edge("it", "consolidation")
    builder.add_edge("clarification", END)
    builder.add_edge("human_review", END)
    builder.add_edge("unknown", END)
    builder.add_edge("multi", "consolidation")
    builder.add_edge("finance_hr_crosscheck", "consolidation")

    builder.add_edge("consolidation", END)

    return builder.compile()
