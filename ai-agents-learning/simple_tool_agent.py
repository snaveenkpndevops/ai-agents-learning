from langchain_community.llms import Ollama

llm = Ollama(model="mistral")


def calculator(expression):
    return eval(expression)


question = input("Ask: ")

prompt = f"""
You are an AI assistant.

If the user asks a math question,
return ONLY the mathematical expression.

Question:
{question}
"""

response = llm.invoke(prompt)

print("Generated Expression:")
print(response)