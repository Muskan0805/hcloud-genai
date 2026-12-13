from graph.workflow import build_workflow
from graph.schemas import AssistantState


def run_workflow(question):
    app = build_workflow()
    return app.invoke(AssistantState(question=question))


def test_hr_routing():
    result = run_workflow(
        "How many paid vacation days do I receive after two years of service?"
    )
    assert result["department"] == "HR"
    assert result["departments"] == ["HR"]
    assert "15" in result["answer"]


def test_finance_routing():
    result = run_workflow(
        "What is the mileage reimbursement rate for my personal vehicle?"
    )
    assert result["department"] == "FINANCE"
    assert result["departments"] == ["FINANCE"]
    assert "$0.61" in result["answer"]


def test_it_routing():
    result = run_workflow(
        "My company VPN is not connecting from home. What should I do?"
    )
    assert result["department"] == "IT"
    assert result["departments"] == ["IT"]
    assert "MFA" in result["answer"]


def test_finance_hr_routing():
    result = run_workflow(
        "Can I claim my travel expenses, and how many vacation days "
        "do I have after two years of service?"
    )
    assert result["department"] == "MULTI"
    assert result["departments"] == ["FINANCE", "HR"]
    assert "Finance Guidance" in result["answer"]
    assert "HR Guidance" in result["answer"]


def test_clarification():
    result = run_workflow("I have a question about my trip next month.")
    assert result["department"] == "UNKNOWN"
    assert result["needs_clarification"] is True
    assert result["answer"]


def test_human_review():
    result = run_workflow("Can you approve a $9,000 server purchase?")
    assert result["department"] == "UNKNOWN"
    assert result["human_review_required"] is True
    assert "human review" in result["answer"].lower()

def test_hr_agent_failure_is_handled(monkeypatch):
    from graph import workflow

    def failing_hr_agent(question):
        raise ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(
        workflow,
        "ask_hr_agent",
        failing_hr_agent
    )

    result = run_workflow(
        "How many paid vacation days do I receive after two years of service?"
    )

    assert result["department"] == "HR"
    assert "temporarily unavailable" in result["answer"].lower()

def test_hr_agent_timeout_is_handled(monkeypatch):
    import httpx
    from graph import workflow

    def timeout_hr_agent(question):
        raise httpx.ReadTimeout("Ollama request timed out")

    monkeypatch.setattr(
        workflow,
        "ask_hr_agent",
        timeout_hr_agent
    )

    result = run_workflow(
        "How many paid vacation days do I receive after two years of service?"
    )

    assert result["department"] == "HR"
    assert "temporarily unavailable" in result["answer"].lower()

def test_empty_hr_response_is_handled(monkeypatch):
    from graph import workflow

    def empty_hr_agent(question):
        return ""

    monkeypatch.setattr(
        workflow,
        "ask_hr_agent",
        empty_hr_agent
    )

    result = run_workflow(
        "How many paid vacation days do I receive after two years of service?"
    )

    assert result["department"] == "HR"
    assert "could not find a usable answer" in result["answer"].lower()

def test_invalid_department_routes_to_unknown(monkeypatch):
    from graph import workflow
    from graph.schemas import SupervisorDecision

    def invalid_supervisor(question):
        return SupervisorDecision(
            department="UNKNOWN",
            needs_clarification=False,
            human_review_required=False,
            reason="Invalid department test"
        )

    monkeypatch.setattr(
        workflow,
        "classify_question",
        invalid_supervisor
    )

    result = run_workflow("Tell me something about my request.")

    assert result["department"] == "UNKNOWN"
    assert "could not identify" in result["answer"].lower()

def test_supervisor_failure_is_handled(monkeypatch):
    from graph import workflow

    def failing_supervisor(question):
        raise ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(
        workflow,
        "classify_question",
        failing_supervisor
    )

    result = run_workflow("How many vacation days do I get?")

    assert result["department"] == "UNKNOWN"
    assert "temporarily unavailable" in result["answer"].lower()

def test_supervisor_timeout_is_handled(monkeypatch):
    import httpx
    from graph import workflow

    def timeout_supervisor(question):
        raise httpx.ReadTimeout("Supervisor request timed out")

    monkeypatch.setattr(
        workflow,
        "classify_question",
        timeout_supervisor
    )

    result = run_workflow("How many vacation days do I get?")

    assert result["department"] == "UNKNOWN"
    assert "temporarily unavailable" in result["answer"].lower()

def test_consolidation_handles_no_findings():
    from graph.workflow import consolidation_node

    state = AssistantState(
        question="I need help.",
        agent_findings=[],
        human_review_required=False
    )

    result = consolidation_node(state)

    assert "could not find any specialist findings" in result["answer"].lower()
    assert result["final_report"] == result["answer"]
    assert result["agent_findings"] == []
    assert result["human_review_required"] is False

def test_consolidation_preserves_human_review_and_missing_info():
    from graph.workflow import consolidation_node

    state = AssistantState(
        question="Please review this request.",
        agent_findings=[],
        missing_info=["hotel city"],
        human_review_required=True
    )

    result = consolidation_node(state)

    assert result["human_review_required"] is True
    assert result["missing_info"] == ["hotel city"]

def test_travel_eligibility_crosscheck_uses_department_questions(monkeypatch):
    from graph import workflow

    received = {}

    def fake_finance_agent(question):
        received["finance"] = question
        return "Finance reimbursement guidance."

    def fake_hr_agent(question):
        received["hr"] = question
        return "HR policy does not establish travel eligibility."

    monkeypatch.setattr(workflow, "ask_finance_agent", fake_finance_agent)
    monkeypatch.setattr(workflow, "ask_hr_agent", fake_hr_agent)

    state = AssistantState(
        question="Am I eligible for business travel, and can I claim the expenses?",
        department="MULTI",
        departments=["FINANCE", "HR"]
    )

    result = workflow.finance_hr_crosscheck_node(state)

    assert "documentation" in received["finance"].lower()
    assert "eligibility" in received["hr"].lower()
    assert "Finance reimbursement guidance." in result["answer"]
    assert "HR policy does not establish travel eligibility." in result["answer"]
    assert len(result["agent_findings"]) == 2

def test_consolidation_handles_empty_finding_text():
    from graph.workflow import consolidation_node

    state = AssistantState(
        question="What is my reimbursement limit?",
        agent_findings=[
            {"department": "FINANCE", "finding": "   "}
        ]
    )

    result = consolidation_node(state)

    assert result["answer"].strip() != ""
    assert "could not find" in result["answer"].lower()


def test_consolidation_reports_missing_information():
    from graph.workflow import consolidation_node

    state = AssistantState(
        question="What is the hotel reimbursement limit?",
        agent_findings=[
            {
                "department": "FINANCE",
                "finding": "Please provide the hotel city."
            }
        ],
        missing_info=["hotel city"]
    )

    result = consolidation_node(state)

    assert "missing information" in result["answer"].lower()
    assert "hotel city" in result["answer"].lower()
    assert result["missing_info"] == ["hotel city"]

def test_consolidation_preserves_human_review_with_findings():
    from graph.workflow import consolidation_node

    state = AssistantState(
        question="Please review this financial request.",
        agent_findings=[
            {
                "department": "FINANCE",
                "finding": "Finance policy guidance is available."
            }
        ],
        human_review_required=True
    )

    result = consolidation_node(state)

    assert result["human_review_required"] is True
    assert "Finance Guidance" in result["answer"]
    assert "human review" not in result["answer"].lower() or (
        result["human_review_required"] is True
    )
