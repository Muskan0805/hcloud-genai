
from agents import it_agent


def test_account_lockout_policy(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return (
            "Source: IT_Support_Guide.pdf\n"
            "Page: 1\n"
            "Account lockout policy."
        )

    monkeypatch.setattr(
        it_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    answer = it_agent.ask_it_agent(
        "What happens after five failed sign-in attempts?"
    )

    assert "five failed sign-in attempts" in answer.lower()
    assert "15 minutes" in answer
    assert "immediately" in answer.lower()
    assert "IT_Support_Guide.pdf" in answer
    assert "Page: 1" in answer


def test_vpn_troubleshooting(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return (
            "Source: IT_Support_Guide.pdf\n"
            "Page: 1\n"
            "VPN troubleshooting policy."
        )

    monkeypatch.setattr(
        it_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    answer = it_agent.ask_it_agent(
        "I cannot connect to the company VPN. What should I do?"
    )

    assert "password is current" in answer
    assert "MFA" in answer
    assert "Restart the VPN client" in answer
    assert "home internet connection" in answer
    assert "IT_Support_Guide.pdf" in answer


def test_employee_onboarding_not_documented(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return (
            "Source: IT_Support_Guide.pdf\n"
            "Page: 1\n"
            "IT support policy."
        )

    monkeypatch.setattr(
        it_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    answer = it_agent.ask_it_agent(
        "How do I configure a new employee laptop?"
    )

    assert "does not provide" in answer.lower()
    assert "IT Help Desk" in answer
    assert "laptop configuration" in answer.lower()
    assert "Policy reference:" not in answer


def test_software_request_policy(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return (
            "Source: IT_Support_Guide.pdf\n"
            "Page: 1\n"
            "Software requests must be submitted through the IT portal. "
            "Allow 2 business days for review and installation."
        )

    class FakeResponse:
        content = (
            "Submit new software requests through the IT portal. "
            "Allow 2 business days for review and installation."
        )

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(
        it_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        it_agent,
        "create_it_agent",
        lambda: FakeLLM()
    )

    answer = it_agent.ask_it_agent(
        "How can I request new software?"
    )

    assert "IT portal" in answer
    assert "2 business days" in answer
    assert "IT_Support_Guide.pdf" in answer
    assert "Page: 1" in answer
