from graph.workflow import build_workflow
from graph.schemas import AssistantState


MAX_CLARIFICATION_ROUNDS = 2


def main():
    app = build_workflow()

    print("\n" + "=" * 55)
    print("       HCLOUD INNOVATION AI ASSISTANT")
    print("=" * 55)
    print("Ask questions about HR, Finance, or IT.")
    print("Type 'exit' or 'quit' to close the assistant.")
    print("=" * 55)

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAssistant: Goodbye!")
            break

        if not question:
            print("Assistant: Please enter a question.")
            continue

        try:
            clarification_rounds = 0
            current_question = question
            conversation_context = question

            while True:
                state = AssistantState(question=current_question)
                result = app.invoke(state)

                if result["needs_clarification"]:
                    if clarification_rounds >= MAX_CLARIFICATION_ROUNDS:
                        print(
                            "\nAssistant: I still need more information. "
                            "Please contact the appropriate department."
                        )
                        break

                    print("\nAssistant (Clarification):")
                    print(result["answer"])

                    clarification = input("\nYou: ").strip()

                    if clarification.lower() in ["exit", "quit"]:
                        print("\nAssistant: Goodbye!")
                        return

                    if not clarification:
                        print("Assistant: Please provide more details.")
                        continue

                    clarification_rounds += 1
                    conversation_context += (
                        "\nUser clarification: " + clarification
                    )

                    current_question = (
                        "Original request and conversation context:\n"
                        + conversation_context
                        + "\nAnswer the user's original request using "
                        "all clarification details provided."
                    )
                    continue

                department = result["department"]
                answer = result["answer"]

                if (
                    department == "FINANCE"
                    and "hotel" in current_question.lower()
                    and "city" in answer.lower()
                    and clarification_rounds >= MAX_CLARIFICATION_ROUNDS
                ):
                    print(
                        "\nAssistant: I could not identify a supported city "
                        "after two clarification attempts. Please provide a "
                        "recognized city or contact the Finance department."
                    )
                    break

                if department == "MULTI":
                    print("\nAssistant (Multiple Departments):")
                elif department in ["HR", "FINANCE", "IT"]:
                    print(f"\nAssistant ({department}):")
                elif result["human_review_required"]:
                    print("\nAssistant (Human Review):")
                else:
                    print("\nAssistant:")

                print(answer)

                # Ask for another detail if Finance needs the hotel city.
                if (
                    department == "FINANCE"
                    and "hotel" in current_question.lower()
                    and "city" in answer.lower()
                    and clarification_rounds < MAX_CLARIFICATION_ROUNDS
                ):
                    clarification = input("\nYou: ").strip()

                    if clarification.lower() in ["exit", "quit"]:
                        print("\nAssistant: Goodbye!")
                        return

                    if clarification:
                        clarification_rounds += 1
                        conversation_context += (
                            "\nHotel city: " + clarification
                        )
                        current_question = (
                            "Determine the hotel reimbursement limit for "
                            "this request using the original conversation: "
                            + conversation_context
                        )
                        continue

                break

        except Exception:
            print(
                "\nAssistant: Sorry, something went wrong. "
                "Please try again."
            )


if __name__ == "__main__":
    main()
