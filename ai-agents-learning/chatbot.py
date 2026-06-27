from langchain_community.llms import Ollama

# Load local LLM
llm = Ollama(model="mistral")

print("AI Chatbot Started!")
print("Type 'exit' to quit.\n")

while True:

    # Get user input
    user_input = input("You: ")

    # Exit condition
    if user_input.lower() == "exit":
        print("Chatbot stopped.")
        break

    # Send prompt to LLM
    response = llm.invoke(user_input)

    # Print response
    print("\nAI:", response)
    print()