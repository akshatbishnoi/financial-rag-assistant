import streamlit as st
import requests
import json

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="SEC Filing RAG",
    page_icon="📊",
    layout="wide"
)

st.title("📊 SEC Filing Research Assistant")
st.caption("Ask questions about Apple and Microsoft's 10-K filings")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This assistant uses **Retrieval-Augmented Generation (RAG)** 
    to answer questions grounded in real SEC 10-K filings.
    
    **Available companies:**
    - 🍎 Apple (2025 10-K)
    - 🪟 Microsoft (2025 10-K)
    
    **Powered by:**
    - LangGraph agent
    - LlamaIndex + ChromaDB
    - Llama 3.1 (local)
    """)

    st.divider()
    st.header("Example questions")
    examples = [
        "What are Apple's main risk factors?",
        "What were Microsoft's revenue figures?",
        "Compare Apple and Microsoft's business segments",
        "What does Apple say about AI in their filing?",
        "What are Microsoft's main cloud products?"
    ]
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.question = example

# Main chat area
if "messages" not in st.session_state:
    st.session_state.messages = []

if "question" not in st.session_state:
    st.session_state.question = ""

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input
question = st.chat_input(
    "Ask a question about Apple or Microsoft's 10-K filings...",
)

# Handle example button clicks
if st.session_state.question and not question:
    question = st.session_state.question
    st.session_state.question = ""

if question:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Call API and stream response
    with st.chat_message("assistant"):
        with st.spinner("Searching filings and generating answer..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=120
                )
                response.raise_for_status()
                data = response.json()
                answer = data["answer"]
                st.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
            except requests.exceptions.Timeout:
                st.error("Request timed out. The model is taking too long.")
            except Exception as e:
                st.error(f"Error: {str(e)}")