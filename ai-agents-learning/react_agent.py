from langchain_ollama import OllamaLLM

# ==========================================
# STEP 1 - DEFINE TOOLS
# ==========================================

def calculator(expression):
    """Perform mathematical calculations"""
    return str(eval(expression))


def uppercase(text):
    """Convert text to uppercase"""
    return text.upper()


def current_year():
    """Return current year"""
    return "2026"


# ==========================================
# STEP 2 - TOOL REGISTRY
# ==========================================

tools = {
    "calculator": calculator,
    "uppercase": uppercase,
    "current_year": current_year
}

# ==========================================
# STEP 3 - LOAD LLM
# ==========================================

llm = OllamaLLM(model="mistral")

print("ReAct Agent Started")
print("Type 'exit' to quit\n")

# ==========================================
# STEP 4 - AGENT LOOP
# ==========================================

while True:

    question = input("Ask: ")

    if question.lower() == "exit":
        print("Agent stopped.")
        break

    # ======================================
    # STEP 5 - AGENT REASONING
    # ======================================

    prompt = f"""
You are an AI Agent.

Available Tools:

1. calculator
   Use for mathematical calculations.

2. uppercase
   Use when user wants text converted to capital letters.

3. current_year
   Use when user asks about current year or date.

Rules:

- Return ONLY ONE tool name.
- Do not explain.
- Do not return anything else.

Question:
{question}
"""

    tool_name = llm.invoke(prompt).strip()

    print("\nThought:")
    print(f"I should use '{tool_name}' tool")

    # ======================================
    # STEP 6 - TOOL EXECUTION
    # ======================================

    if tool_name == "current_year":

        result = tools["current_year"]()

    elif tool_name == "uppercase":

        text = input(
            "Enter text to convert: "
        )

        result = tools["uppercase"](text)

    elif tool_name == "calculator":

        expression = input(
            "Enter mathematical expression: "
        )

        result = tools["calculator"](expression)

    else:

        result = (
            "No suitable tool found"
        )

    # ======================================
    # STEP 7 - OBSERVATION
    # ======================================

    print("\nObservation:")
    print(result)

    print("\n" + "=" * 50 + "\n")