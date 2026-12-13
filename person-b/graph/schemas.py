from typing import Literal
from pydantic import BaseModel, Field

class SupervisorDecision(BaseModel):
    department: Literal["HR", "FINANCE", "IT", "MULTI", "UNKNOWN"] = Field(
        description="Department responsible for handling the user's question."
    )

    needs_clarification: bool = Field(
        description="Whether the supervisor needs more information from the user."
    )

    clarification_question: str = Field(
        default="",
        description="Question to ask the user when clarification is needed."
    )

    human_review_required: bool = Field(
        default=False,
        description="Whether the request requires review by a human."
    )

    reason: str = Field(
        description="Brief explanation for the department classification and routing decision."
    )

class AssistantState(BaseModel):
    question: str
    department: str = "UNKNOWN"
    departments: list[str] = Field(default_factory=list)
    answer: str = ""
    needs_clarification: bool = False
    clarification_question: str = ""
    human_review_required: bool = False
    reason: str = ""
    clarification_count: int = 0
    assigned_agent: str = ""
    retrieved_docs: list[dict] = Field(default_factory=list)
    agent_findings: list[dict] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    final_report: str = ""
