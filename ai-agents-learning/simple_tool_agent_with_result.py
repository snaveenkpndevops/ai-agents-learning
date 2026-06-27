from langchain_community.llms import Ollama

llm = Ollama(model="mistral")

def calculator(expression):
    return eval(expression)

question = input("Ask: ")

prompt = f"""
You are an AI assistant.

Convert the user's math question into a Python mathematical expression.

Return ONLY the expression.

Question:
{question}
"""

expression = llm.invoke(prompt).strip()

print("\nGenerated Expression:")
print(expression)

result = calculator(expression)

print("\nTool Result:")
print(result)