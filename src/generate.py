"""
generate.py
Takes retrieved chunks + the user's query, builds a grounded prompt,
and generates a final answer using the local Ollama model.
"""

import ollama

OLLAMA_MODEL = "llama3.2:3b"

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


def generate_answer(query, retrieved_chunks):
    context = build_context(retrieved_chunks)
    prompt = GENERATION_PROMPT_TEMPLATE.format(context=context, query=query)

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    return response["message"]["content"].strip()


if __name__ == "__main__":
    # Quick standalone test using fake sample chunks, before wiring
    # this into the full graph — isolates whether generation itself
    # works before adding more moving parts.
    sample_chunks = [
        {"page": 2, "text": "Recruitment begins with workforce planning and job analysis, followed by job postings, resume screening, interviews, and background checks."},
        {"page": 0, "text": "Human Resources (HR) is responsible for managing the employee lifecycle, from hiring to retirement."},
    ]

    test_query = "What is the hiring process?"
    print(f"Query: {test_query}\n")

    answer = generate_answer(test_query, sample_chunks)
    print(f"Generated Answer:\n{answer}")