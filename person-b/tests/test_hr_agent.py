from agents import hr_agent


def test_vacation_entitlement_for_two_years(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: HR_Policy.pdf\nPage: 1\nVacation entitlement policy."

    class FakeResponse:
        content = "Employees with two years of service receive 15 paid vacation days."

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        hr_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        hr_agent,
        "create_hr_agent",
        lambda: FakeLLM()
    )

    answer = hr_agent.ask_hr_agent(
        "How many paid vacation days do I receive after two years?"
    )

    assert "15" in answer
    assert "HR_Policy.pdf" in answer
    assert "Page: 1" in answer

def test_sick_leave_policy(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: HR_Policy.pdf\nPage: 1\nSick leave policy."

    class FakeResponse:
        content = (
            "Employees receive 10 paid sick days per year. "
            "A doctor's note is required for absences longer "
            "than 3 consecutive days."
        )

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        hr_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        hr_agent,
        "create_hr_agent",
        lambda: FakeLLM()
    )

    answer = hr_agent.ask_hr_agent(
        "How many sick days do employees receive?"
    )

    assert "10" in answer
    assert "3 consecutive days" in answer
    assert "HR_Policy.pdf" in answer

def test_employee_benefits(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: HR_Policy.pdf\nPage: 1\nEmployee benefits policy."

    class FakeResponse:
        content = (
            "Full-time employees receive health and dental coverage, "
            "retirement matching up to 4%, and a $1,000 annual "
            "professional development allowance."
        )

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        hr_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        hr_agent,
        "create_hr_agent",
        lambda: FakeLLM()
    )

    answer = hr_agent.ask_hr_agent(
        "What benefits do full-time employees receive?"
    )

    assert "health and dental" in answer.lower()
    assert "4%" in answer
    assert "$1,000" in answer
    assert "HR_Policy.pdf" in answer

def test_company_travel_eligibility_not_established(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: HR_Policy.pdf\nPage: 1\nHR policy context."

    class FakeResponse:
        content = (
            "The HR policy does not establish whether an employee "
            "is eligible or authorized for company travel. "
            "Please contact HR for confirmation."
        )

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        hr_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        hr_agent,
        "create_hr_agent",
        lambda: FakeLLM()
    )

    answer = hr_agent.ask_hr_agent(
        "Am I eligible for company travel?"
    )

    assert "does not establish" in answer.lower()
    assert "HR_Policy.pdf" in answer
    assert "Page: 1" in answer

def test_empty_policy_retrieval(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return ""

    class FakeResponse:
        content = (
            "I could not find sufficient HR policy information "
            "to answer this question. Please contact HR for confirmation."
        )

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        hr_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        hr_agent,
        "create_hr_agent",
        lambda: FakeLLM()
    )

    answer = hr_agent.ask_hr_agent(
        "What is the company's relocation allowance?"
    )

    assert "insufficient" in answer.lower() or "could not find" in answer.lower()
    assert "Policy reference:" not in answer
