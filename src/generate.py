"""
generate.py
Takes retrieved chunks + the user's query, builds a grounded prompt,
and generates a final answer — using EITHER a local Ollama model or
the Groq API, depending on the LLM_PROVIDER setting.

Why two backends: Ollama is free and fully local, perfect for zero-cost
development. But Hugging Face Spaces (our deployment target) can't run
a local Ollama server, so the deployed version switches to Groq's free
tier API instead. Same prompt logic, different backend underneath.
"""

import os
from dotenv import load_dotenv
import ollama
from groq import Groq

load_dotenv()  # reads variables from .env into the environment

# --- Config: change this one line to switch backends ---
# "ollama" = local, free, no API key needed
# "groq"   = hosted, free tier, needs GROQ_API_KEY in .env
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

OLLAMA_MODEL = "llama3.2:3b"
GROQ_MODEL = "llama-3.1-8b-instant"  # fast, free-tier Groq model

GENERATION_PROMPT_TEMPLATE = """You are an HR assistant. Answer the user's question using ONLY the context provided below.
If the context doesn't contain enough information to answer, say so honestly — do not make up information.

Context:
{context}

Question: {query}

Answer:"""


def build_context(retrieved_chunks):
    """Formats retrieved chunks into a single context string, with page
    numbers included so the answer can be traced back to a source."""
    context_parts = []
    for chunk in retrieved_chunks:
        context_parts.append(f"[Page {chunk['page']}]: {chunk['text']}")
    return "\n\n".join(context_parts)


def _generate_with_ollama(prompt):
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip()


def _generate_with_groq(prompt):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def generate_answer(query, retrieved_chunks):
    context = build_context(retrieved_chunks)
    prompt = GENERATION_PROMPT_TEMPLATE.format(context=context, query=query)

    if LLM_PROVIDER == "groq":
        return _generate_with_groq(prompt)
    else:
        return _generate_with_ollama(prompt)


if __name__ == "__main__":
    sample_chunks = [
        {"page": 2, "text": "Recruitment begins with workforce planning and job analysis, followed by job postings, resume screening, interviews, and background checks."},
        {"page": 0, "text": "Human Resources (HR) is responsible for managing the employee lifecycle, from hiring to retirement."},
    ]

    test_query = "What is the hiring process?"
    print(f"Using LLM_PROVIDER: {LLM_PROVIDER}")
    print(f"Query: {test_query}\n")

    answer = generate_answer(test_query, sample_chunks)
    print(f"Generated Answer:\n{answer}")