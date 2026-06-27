# Import Ollama model
from langchain_community.llms import Ollama

# Load local model
llm = Ollama(
    model="mistral",
    temperature=0.7
)

# -----------------------------
# SYSTEM PROMPT
# -----------------------------
system_prompt = """
You are an expert English teacher.
Explain everything in simple language.
Always give examples.
Keep answers short and beginner friendly.
"""

# -----------------------------
# USER PROMPT
# -----------------------------
user_prompt = "What is Artificial Intelligence?"

# Combine prompts
final_prompt = f"""
System:
{system_prompt}

User:
{user_prompt}
"""

# Generate response
response = llm.invoke(final_prompt)

# Print output
print(response)