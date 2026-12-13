from agents import finance_agent

def test_hotel_question_without_city_asks_for_city(monkeypatch):


    llm_called = False

    def fake_retrieve_policy(query, department, k=4):
        return "Source: Travel_Policy.pdf\nPage: 1\nHotel limit policy."

    def fake_create_finance_agent():
        nonlocal llm_called
        llm_called = True
        raise AssertionError("LLM should not be called when the city is missing.")

    monkeypatch.setattr(
        finance_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    monkeypatch.setattr(
        finance_agent,
        "create_finance_agent",
        fake_create_finance_agent
    )
    answer = finance_agent.ask_finance_agent(
        "What is the maximum hotel reimbursement per night?"
    )

    assert "city" in answer.lower()
    assert llm_called is False

def test_calgary_hotel_limit_is_200(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: Travel_Policy.pdf\nPage: 1\nHotel limit policy."

    monkeypatch.setattr(
        finance_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    answer = finance_agent.ask_finance_agent(
        "What is the maximum hotel reimbursement per night in Calgary?"
    )

    assert "$200" in answer
    assert "$250" not in answer

def test_toronto_hotel_limit_is_250(monkeypatch):
    def fake_retrieve_policy(query, department, k=4):
        return "Source: Travel_Policy.pdf\nPage: 1\nHotel limit policy."

    monkeypatch.setattr(
        finance_agent,
        "retrieve_policy",
        fake_retrieve_policy
    )

    answer = finance_agent.ask_finance_agent(
        "What is the maximum hotel reimbursement per night in Toronto?"
    )

    assert "$250" in answer
    assert "$200" not in answer
