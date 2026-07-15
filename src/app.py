"""
app.py
Streamlit UI for the agentic RAG pipeline. Wraps the LangGraph we built
on Day 5-6 in a simple chat interface.
"""

import streamlit as st
from graph import build_graph

st.set_page_config(page_title="HR Assistant (Agentic RAG)", page_icon="💼")

st.title("💼 HR Assistant")
st.caption("Agentic RAG pipeline with query routing, hybrid retrieval, and local LLM generation")
with st.sidebar:
    st.header("About this project")
    st.markdown("""
    An **agentic RAG pipeline** that:
    - Routes queries before deciding whether to retrieve
    - Combines dense (FAISS) + sparse (BM25) hybrid retrieval
    - Generates grounded answers using a local LLM (Ollama)
    - Achieves 100% hit rate / 1.0 MRR on evaluation set
    """)
    st.divider()
    st.caption("Ask questions about the HR policy document loaded into this system.")

# --- Load the graph once, cached across reruns ---
# Streamlit reruns the whole script on every interaction by default, so
# without caching, we'd reload the embedding model and rebuild indexes
# on every single message — very slow. @st.cache_resource prevents that.
@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

# --- Chat history stored in Streamlit's session state ---
# (session_state persists across reruns within the same browser session)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# --- Chat input ---
user_query = st.chat_input("Ask a question about the HR document...")

if user_query:
    # Show the user's message immediately
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # Run the query through the graph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = graph.invoke({
                "query": user_query,
                "category": None,
                "retrieved_chunks": None,
                "response": None,
            })
            answer = result["response"]
            st.write(answer)

            # Show retrieved sources if this was a retrieval-based answer
            if result.get("retrieved_chunks"):
                with st.expander("📄 Sources used"):
                    for chunk in result["retrieved_chunks"]:
                        st.markdown(f"**Page {chunk['page']}:** {chunk['text'][:200]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer})