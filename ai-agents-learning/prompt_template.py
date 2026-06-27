# Import Ollama model
from langchain_community.llms import Ollama

# Correct PromptTemplate import
from langchain_core.prompts import PromptTemplate

# Load local model
llm = Ollama(
    model="mistral",
    temperature=0.7
)

# -----------------------------
# CREATE PROMPT TEMPLATE
# -----------------------------

template = """
You are a helpful AI teacher.

Explain the topic: {topic}

Explain in simple words with one example.
"""

prompt_template = PromptTemplate(
    input_variables=["topic"],
    template=template
)

# -----------------------------
# PASS DYNAMIC VALUE
# -----------------------------

final_prompt = prompt_template.format(
    topic="Artificial Intelligence"
)

# Send to LLM
response = llm.invoke(final_prompt)

# Print response
print(response)