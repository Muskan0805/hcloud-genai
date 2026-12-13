from graph.supervisor import classify_question


def test_hr_vacation_question():
    result = classify_question(
        "How many vacation days do I get after two years?"
    )
    assert result.department == "HR"
    assert result.needs_clarification is False


def test_finance_mileage_question():
    result = classify_question(
        "What mileage rate applies to driving my own car?"
    )
    assert result.department == "FINANCE"


def test_it_vpn_question():
    result = classify_question(
        "I cannot log in to the VPN from home."
    )
    assert result.department == "IT"


def test_vague_trip_requires_clarification():
    result = classify_question(
        "I have a question about my trip next month."
    )
    assert result.department == "UNKNOWN"
    assert result.needs_clarification is True
    assert result.clarification_question != ""


def test_server_purchase_requires_human_review():
    result = classify_question(
        "Can you approve my 9,000 dollar purchase of new servers?"
    )
    assert result.department == "UNKNOWN"
    assert result.human_review_required is True


def test_workplace_complaint_requires_hr_review():
    result = classify_question(
        "My manager treats me unfairly and I want to file a formal complaint."
    )
    assert result.department == "HR"
    assert result.human_review_required is True

def test_finance_travel_eligibility_requires_hr_crosscheck():
    result = classify_question(
        "Am I eligible for company travel, and can I claim the related expenses?"
    )
    assert result.department == "MULTI"


def test_hotel_reimbursement_stays_finance_only():
    result = classify_question(
        "Can I claim my hotel expenses for a business trip?"
    )
    assert result.department == "FINANCE"
