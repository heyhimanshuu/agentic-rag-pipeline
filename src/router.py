"""
router.py
Classifies incoming queries into one of three categories using EITHER a
local Ollama model or the Groq API, depending on LLM_PROVIDER — same
switching logic as generate.py, since this also calls an LLM.
"""

import os
from dotenv import load_dotenv
import ollama
from groq import Groq

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

OLLAMA_MODEL = "llama3.2:3b"
GROQ_MODEL = "llama-3.1-8b-instant"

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


def _classify_with_ollama(prompt):
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip().upper()


def _classify_with_groq(prompt):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip().upper()


def classify_query(query):
    """Sends the query to the configured LLM provider and returns one of:
    'NEEDS_RETRIEVAL', 'GREETING', or 'OUT_OF_SCOPE'."""

    prompt = ROUTER_PROMPT_TEMPLATE.format(query=query)

    if LLM_PROVIDER == "groq":
        raw_output = _classify_with_groq(prompt)
    else:
        raw_output = _classify_with_ollama(prompt)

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

    print(f"Using LLM_PROVIDER: {LLM_PROVIDER}\n")
    print("--- Router Classification Test ---\n")
    for q in test_queries:
        category = classify_query(q)
        print(f"Query: '{q}'")
        print(f"  → Classified as: {category}\n")