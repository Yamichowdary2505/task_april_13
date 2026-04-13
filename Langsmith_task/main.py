from langchain_groq import ChatGroq
from langsmith import traceable
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",   # fast & free on Groq
    temperature=0
)

conversation_history = []

@traceable(
    name="chat_turn",
    tags=["multi-turn-bot", "groq"],
    metadata={"model": "llama3-8b-8192"}
)
def chat(user_message: str) -> str:
    # Add user message to history
    conversation_history.append(HumanMessage(content=user_message))

    # Send full history → gives multi-turn memory
    response = llm.invoke(conversation_history)

    bot_reply = response.content

    # Save bot reply to history
    conversation_history.append(AIMessage(content=bot_reply))

    return bot_reply

def main():
    print("=" * 50)
    print("   🤖 Multi-turn Bot")
    print("=" * 50)
    print("Type 'quit' to exit | 'reset' to clear history\n")

    while True:
        user = input("You: ").strip()

        if not user:
            continue
        if user.lower() == "quit":
            print("Goodbye! 👋")
            break
        if user.lower() == "reset":
            conversation_history.clear()
            print("🔄 Conversation reset.\n")
            continue

        try:
            reply = chat(user)
            print(f"Bot: {reply}\n")
        except Exception as e:
            print(f"⚠️  Error: {e}\n")


if __name__ == "__main__":
    main()