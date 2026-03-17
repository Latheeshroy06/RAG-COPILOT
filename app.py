import streamlit as st
from rag.pipeline import get_answer
from ingestion.loader import load_documents
from ingestion.chunker import chunk_documents
from vectorstore.store import build_vectorstore, load_vectorstore
import os

st.set_page_config(
    page_title="RAG Copilot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Copilot")
st.subheader("Ask questions from your documents!")


with st.sidebar:
    st.header("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("📥 Process Documents"):
            with st.spinner("Processing documents..."):
                
                for file in uploaded_files:
                    with open(f"./Data/{file.name}", "wb") as f:
                        f.write(file.getbuffer())
                
                docs = load_documents("./Data")
                chunks = chunk_documents(docs)
                build_vectorstore(chunks)
                st.success("✅ Documents processed!")

    st.divider()
    st.markdown("### 💡 Tips")
    st.markdown("- Upload your documents first")
    st.markdown("- Ask clear questions")
    st.markdown("- Follow up with more questions")


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Ask a question about your documents..."):
    
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    with st.chat_message("user"):
        st.markdown(prompt)

    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = get_answer(prompt)
            answer = result["answer"]
            sources = result["sources"]
            
            
            st.markdown(answer)
            
            
            if sources:
                st.divider()
                st.markdown("**📚 Sources:**")
                for source in sources:
                    st.markdown(f"- `{source}`")
            
            
            full_response = f"{answer}\n\n**📚 Sources:** {', '.join(sources)}"
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })
            