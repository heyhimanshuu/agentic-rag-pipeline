"""
graph.py
Builds the LangGraph state machine: router -> (retrieve | direct response).
This is the core "agentic" structure of the project — the query's path
through the system is decided dynamically, not fixed.
"""

from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from generate import generate_answer
from router import classify_query
from hybrid_retrieval import load_everything, hybrid_search


# --- State definition ---
# LangGraph passes a shared "state" dict between nodes. Each node reads
# from it and can update it. TypedDict just gives us a clear schema.
class GraphState(TypedDict):
    query: str
    category: Optional[str]
    retrieved_chunks: Optional[list]
    response: Optional[str]


# --- Load retrieval components once, at module level ---
# (not inside a node function) so we don't reload the embedding model
# and rebuild indexes on every single query — that would be very slow.
print("Loading retrieval components (this happens once)...")
chunks, faiss_index, bm25_index, embed_model = load_everything()
print("Ready.\n")


# --- Node functions ---

def router_node(state: GraphState) -> GraphState:
    """Classifies the query and stores the category in state."""
    category = classify_query(state["query"])
    return {**state, "category": category}


def retrieve_node(state: GraphState) -> GraphState:
    """Runs hybrid retrieval and stores results in state."""
    results = hybrid_search(
        state["query"], embed_model, faiss_index, bm25_index, chunks, top_k=3
    )
    return {**state, "retrieved_chunks": results}

def generate_node(state: GraphState) -> GraphState:
    """Takes retrieved chunks and generates a final grounded answer."""
    answer = generate_answer(state["query"], state["retrieved_chunks"])
    return {**state, "response": answer}


def direct_response_node(state: GraphState) -> GraphState:
    """Handles GREETING and OUT_OF_SCOPE without retrieval."""
    if state["category"] == "GREETING":
        response = "Hello! I'm here to help answer questions about the HR document. What would you like to know?"
    else:  # OUT_OF_SCOPE
        response = "That question is outside the scope of this HR document. I can only answer HR-related questions."
    return {**state, "response": response}


# --- Conditional routing logic ---

def decide_next_step(state: GraphState) -> str:
    """Reads the category from state and tells LangGraph which node to go to next."""
    if state["category"] == "NEEDS_RETRIEVAL":
        return "retrieve"
    else:
        return "direct_response"


# --- Build the graph ---

def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("router", router_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("direct_response", direct_response_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        decide_next_step,
        {
            "retrieve": "retrieve",
            "direct_response": "direct_response",
        },
    )

    # New: after retrieval, always go to generation before ending
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    workflow.add_edge("direct_response", END)  

    return workflow.compile()


if __name__ == "__main__":
    graph = build_graph()

    test_queries = [
        "What is the hiring process?",
        "hi there",
        "what's the capital of France?",
    ]

    for q in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: '{q}'")
        result = graph.invoke({"query": q, "category": None, "retrieved_chunks": None, "response": None})
        print(f"Category: {result['category']}")
        print(f"\nFinal Answer:\n{result['response']}")