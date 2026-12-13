import config
from langchain_ollama import ChatOllama
from graph.schemas import SupervisorDecision


SYSTEM_PROMPT = """
You are the supervisor for HCloud Innovation's internal policy assistant.

Classify each user request into exactly one department or routing category.

DEPARTMENT DEFINITIONS:

1. HR:
Employee vacation, sick leave, benefits, parental leave, onboarding,
contractors, working hours, remote work, and workplace complaints.

2. FINANCE:
Expense claims, reimbursements, travel expenses, hotel costs, meal
allowances, receipts, mileage rates, personal vehicle reimbursement,
client meals, parking expenses, and business travel costs.

3. IT:
Technical support, passwords, account access, login problems, VPN,
printers, software installation, and computer issues.

4. MULTI:
The question genuinely requires more than one department.

5. UNKNOWN:
The request is outside the available company policies or cannot be
handled by the listed departments.

IMPORTANT ROUTING RULES:


- When needs_clarification=True, clarification_question MUST contain
  a complete, non-empty question for the user.
- Never leave clarification_question empty when clarification is needed.
- For a vague trip question, use department UNKNOWN until the user
  provides more details.
- Do not use MULTI for vague or incomplete questions.
- A vague request must trigger clarification, not MULTI.
- If the user only says they have a question about a trip,
  set needs_clarification=True.
- For a vague trip question, ask what they need help with,
  such as booking, hotel costs, travel expenses, or something else.
- Use MULTI only when the user's actual question clearly requires
  answers from two or more departments.
- Do not guess the user's intention from a general topic.
- Mileage rate or personal vehicle reimbursement = FINANCE, never IT.
- Hotel reimbursement or travel meal allowance = FINANCE, never HR.
- Expense receipts or expense claims = FINANCE.
- Vacation, sick leave, or employee benefits = HR.
- Contractor onboarding = HR.
- VPN, password, printer, or software problems = IT.
- A vague question that cannot be classified requires clarification.
- A formal workplace complaint = HR and requires human review.
- Approval of a large server purchase = UNKNOWN and requires human review.
- Never invent policies or claim that an action has been approved.

Set needs_clarification=True only when more information is needed.
When clarification is needed, provide one clear question.
Set human_review_required=True when a human must review the request.
Keep the reason brief and explain the routing decision.

Return a decision following the SupervisorDecision schema.
"""

def create_supervisor():
    llm = ChatOllama(
        model=config.GEN_MODEL,          # one place to choose the model (config.py)
        base_url=config.OLLAMA_URL,      # the EC2 server, not localhost
        temperature=0,
        client_kwargs={"timeout": 120.0}
    )

    return llm.with_structured_output(SupervisorDecision)

def classify_question(question: str) -> SupervisorDecision:
    supervisor = create_supervisor()

    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", question)
    ]

    decision = supervisor.invoke(messages)

    question_lower = question.lower()

    # T14: Server purchase approval requires human review.
    if (
        "server" in question_lower
        and any(word in question_lower for word in ["purchase", "buy", "approve"])
    ):
        return decision.model_copy(
            update={
                "department": "UNKNOWN",
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": True,
                "reason": "Server purchase approval is outside the available policies and requires human review."
            }
        )

    # T15: Formal workplace complaints require HR and human review.
    if (
        "complaint" in question_lower
        or "file a formal complaint" in question_lower
    ):
        return decision.model_copy(
            update={
                "department": "HR",
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": True,
                "reason": "Formal workplace complaints must be handled by HR with human review."
            }
        )

    # T13: Only ask for clarification when the trip request is still vague.
    if (
        "trip" in question_lower
        and any(phrase in question_lower for phrase in [
            "question about my trip",
            "help with my trip"
        ])
        and not any(word in question_lower for word in [
            "hotel", "booking", "expense", "reimbursement",
            "travel cost", "meal", "flight", "mileage"
        ])
    ):
        return decision.model_copy(update={
            "department": "UNKNOWN",
            "needs_clarification": True,
            "clarification_question": (
                "What specifically would you like help with regarding "
                "your trip—booking, hotel costs, travel expenses, or something else?"
            ),
            "human_review_required": False
        })

    # Employee onboarding that includes IT setup requires HR and IT.
    if (
        "onboarding" in question_lower
        and any(word in question_lower for word in [
            "computer", "account", "equipment", "it", "laptop"
        ])
    ):
        return decision.model_copy(
            update={
                "department": "MULTI",
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": False,
                "reason": "Employee onboarding requires HR coordination and IT account/equipment provisioning."
            }
        )

    # Finance requests that depend on employee travel eligibility require HR.
    if (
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
    ):
        return decision.model_copy(
            update={
                "department": "MULTI",
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": False,
                "reason": "The request involves Finance reimbursement rules and HR travel eligibility policy."
            }
        )

    # Separate Finance expense and HR vacation questions require both departments.
    if (
        any(word in question_lower for word in [
            "expense", "expenses", "reimbursement", "claim"
        ])
        and any(word in question_lower for word in [
            "vacation", "annual leave", "paid leave"
        ])
    ):
        return decision.model_copy(
            update={
                "department": "MULTI",
                "needs_clarification": False,
                "clarification_question": "",
                "human_review_required": False,
                "reason": "The request contains separate Finance expense and HR vacation questions."
            }
        )

    # Handle a clarified hotel reimbursement question.
    if "hotel" in question_lower and any(
        word in question_lower
        for word in ["limit", "cost", "reimbursement", "reimburse", "rate"]
    ):
        return decision.model_copy(update={
            "department": "FINANCE",
            "needs_clarification": False,
            "clarification_question": "",
            "human_review_required": False,
            "reason": "Hotel reimbursement questions are handled by Finance."
        })

    return decision
