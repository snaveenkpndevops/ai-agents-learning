from langchain_community.llms import Ollama

llm = Ollama(model="mistral")

print("AI Chatbot Started!")
print("Type 'exit' to quit.\n")

# Store conversation history
chat_history = ""

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot stopped.")
        break

    # Add user message to history
    chat_history += f"User: {user_input}\n"

    # Improve Prompt Quality (Role based Prompt)
    prompt = f"""
    You are a helpful AI assistant.

    Conversation:
    {chat_history}

    Answer helpfully.
    """

    # Send entire conversation
    response = llm.invoke(prompt)


    # Add AI response to history
    chat_history += f"AI: {response}\n"

    print("-" * 50)
    print("AI:", response)
    print("-" * 50)

    