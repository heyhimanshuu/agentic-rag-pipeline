"""
router.py
Classifies incoming queries into one of three categories using a local
Ollama model, BEFORE any retrieval happens. This is what makes the system
"agentic" rather than a fixed always-retrieve pipeline.
"""

import ollama

OLLAMA_MODEL = "llama3.2:3b"

ROUTER_PROMPT_TEMPLATE = """You are a query classifier for an HR document Q&A system.
Classify the user's query into EXACTLY ONE of these three categories:

1. NEEDS_RETRIEVAL - the query asks about HR policies, processes, or content
   that would require looking up information from an HR document.
   Examples: "what is the leave policy", "how does hiring work", "explain FMLA"

2. GREETING - the query is a greeting, thanks, or casual chitchat with no
   real question. Examples: "hi", "hello", "thanks", "how are you"

3. OUT_OF_SCOPE - the query is unrelated to HR topics entirely.
   Examples: "what's the weather", "write me a poem", "who won the world cup"

Respond with ONLY the category name, nothing else. No explanation, no punctuation.

Query: {query}
Category:"""


def classify_query(query):
    """Sends the query to the local LLM and returns one of:
    'NEEDS_RETRIEVAL', 'GREETING', or 'OUT_OF_SCOPE'."""

    prompt = ROUTER_PROMPT_TEMPLATE.format(query=query)

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_output = response["message"]["content"].strip().upper()

    # Basic safety net: if the model outputs something unexpected
    # (extra words, wrong casing, etc.), default to NEEDS_RETRIEVAL
    # since it's the "safer" fallback — better to retrieve unnecessarily
    # than to wrongly refuse a real question.
    valid_categories = ["NEEDS_RETRIEVAL", "GREETING", "OUT_OF_SCOPE"]
    for category in valid_categories:
        if category in raw_output:
            return category

    return "NEEDS_RETRIEVAL"


if __name__ == "__main__":
    test_queries = [
        "What is the hiring process?",
        "hi there",
        "thanks for your help",
        "what's the capital of France?",
        "explain the leave policy",
        "write me a joke",
    ]

    print("--- Router Classification Test ---\n")
    for q in test_queries:
        category = classify_query(q)
        print(f"Query: '{q}'")
        print(f"  → Classified as: {category}\n")