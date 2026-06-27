# You’re importing the Ollama integration from LangChain
# This lets your Python code talk to local LLMs via Ollama
from langchain_community.llms import Ollama

# Load model
# This connects to a locally running model
# "mistral" refers to the Mistral
# You must have Ollama installed
# And you must have already run: ollama run mistral
llm = Ollama(model="mistral", temperature=2)

prompt = "write a poem about AI"

# Ask question
response = llm.invoke(prompt)

print(response)


