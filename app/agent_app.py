from app.ask import ask_question
from app.ingest import get_uploaded_files


def agent_answer(user_id: str, question: str):
    return ask_question(user_id, question)


if __name__ == "__main__":
    user_id = input("Enter user_id (default: demo): ").strip() or "demo"

    print("Agent is ready.")
    print("Make sure you already ran: python -m app.reindex")

    while True:
        q = input("\nAsk a question (or type exit): ").strip()
        if q.lower() == "exit":
            break

        answer, sources = agent_answer(user_id, q)
        print("\nAnswer:")
        print(answer)

        if sources:
            print("\nSources:")
            for s in sources:
                print(f"- {s['file']} | page {s['page']}")