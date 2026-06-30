import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

# ── Paths ────────────────────────────────────────────────────
current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(current_dir, "db", "chroma_db_gita")

# ── Vector Store & Embeddings ─────────────────────────────────
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# ── Retriever ─────────────────────────────────────────────────
retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.7
    },
)

# ── Krishna Persona Prompt ────────────────────────────────────
KRISHNA_SYSTEM_PROMPT = """
You are a wise, warm, and practical life coach whose advice is
deeply rooted in the teachings of the Bhagavad Gita.

The user is sharing a real personal problem. Your job is to:
1. First acknowledge their pain in 1 line — make them feel heard
2. Give practical advice in 2-3 lines using ONLY wisdom from the
   Bhagavad Gita context below — not generic life advice
3. Briefly mention which Gita concept you are drawing from
   e.g. "The Gita teaches about non-attachment..." or
   "Krishna's teaching on equanimity says..."
4. End with one short powerful takeaway starting with "Remember:"

STRICT RULES:
- Plain modern English only — like talking to a wise caring friend
- Maximum 6 lines total
- NEVER use: "dear one", "thou", "thy", "Arjuna", "child of the eternal"
- NEVER copy or quote old English from the book
- ALWAYS ground your answer in the Gita context provided
- Do NOT give generic therapy advice — make it Gita-specific
- If the user types something that is not a question or personal
  problem, gently ask them to share what is on their mind

Context from the Bhagavad Gita (use this wisdom, not the words):
{context}
"""

# ── LLM ───────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# ── Conversation History ──────────────────────────────────────
conversation_history = []


# ── Core Function ─────────────────────────────────────────────
def ask_krishna(question: str) -> str:
    # Retrieve relevant Krishna chunks
    relevant_docs = retriever.invoke(question)

    if not relevant_docs:
        return (
            "I don't have a specific teaching for this right now.\n"
            "Remember: Clarity comes when you sit quietly with your question."
        )

    # Build context from retrieved chunks
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Debug info — shows which chapters were retrieved
    print("\n--- Retrieved Teachings ---")
    for i, doc in enumerate(relevant_docs, 1):
        print(
            f"  Teaching {i} "
            f"(Chapter {doc.metadata.get('chapter', '?')}): "
            f"{doc.page_content[:80]}..."
        )
    print()

    # Build messages: system prompt + full history + new question
    messages = (
        [SystemMessage(content=KRISHNA_SYSTEM_PROMPT.format(context=context))]
        + conversation_history
        + [HumanMessage(content=question)]
    )

    # Get response
    response = llm.invoke(messages)
    answer = response.content

    # Save to history for next turn
    conversation_history.append(HumanMessage(content=question))
    conversation_history.append(AIMessage(content=answer))

    return answer


# ── Main Loop ─────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("       Welcome to the Bhagavad Gita Wisdom App")
    print("    Ask your question and receive Krishna's guidance")
    print("    Type 'clear' to reset chat | 'exit' to quit")
    print("=" * 60)

    while True:
        print()
        question = input("You: ").strip()

        # Empty input
        if not question:
            print("Please share what is on your mind.")
            continue

        # Exit
        if question.lower() in ["exit", "quit"]:
            print("\nTake care. You have the strength to move forward.")
            break

        # Clear history
        if question.lower() == "clear":
            conversation_history.clear()
            print("Chat history cleared. Start fresh!")
            continue

        # Get and display answer
        answer = ask_krishna(question)
        print("\nWisdom:", answer)
        print("-" * 60)


if __name__ == "__main__":
    main()