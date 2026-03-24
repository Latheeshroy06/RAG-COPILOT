import streamlit as st
from rag.pipeline import get_answer
from ingestion.loader import load_documents
from ingestion.chunker import chunk_documents
from vectorstore.store import build_vectorstore, load_vectorstore
import os

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="RAG Copilot",
    page_icon="🧠",
    layout="wide"
)

# ─── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #f7f6f3;
        border-right: 1px solid #e0e0e0;
    }

    /* Title */
    .main-title {
        font-size: 2.2em;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 0;
    }

    .sub-title {
        font-size: 1em;
        color: #888;
        margin-top: 0;
        margin-bottom: 2em;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #f7f6f3;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 8px;
        border: 1px solid #ebebeb;
    }

    /* Input box */
    [data-testid="stChatInput"] {
        border-radius: 12px;
        border: 1px solid #e0e0e0;
        background-color: #f7f6f3;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2F80ED;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5em 1.5em;
        font-weight: 600;
        width: 100%;
    }

    .stButton > button:hover {
        background-color: #1a6fd4;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #ebebeb;
        margin: 1em 0;
    }

    /* Source tags */
    code {
        background-color: #f0f0f0;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85em;
        color: #2F80ED;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────
col1, col2 = st.columns([1, 8])
with col1:
    st.markdown("## 🧠")
with col2:
    st.markdown('<p class="main-title">RAG Copilot</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Ask questions from your uploaded documents</p>', unsafe_allow_html=True)

st.divider()

# ─── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Documents")
    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected**")
        for f in uploaded_files:
            st.markdown(f"📄 `{f.name}`")

        if st.button("⚡ Process Documents"):
            with st.spinner("Building knowledge base..."):
                os.makedirs("./Data", exist_ok=True)
                for file in uploaded_files:
                    with open(f"./Data/{file.name}", "wb") as f:
                        f.write(file.getbuffer())

                docs = load_documents("./Data")
                chunks = chunk_documents(docs)
                build_vectorstore(chunks)
                st.success("✅ Ready to answer!")

    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("- Upload documents first")
    st.markdown("- Ask specific questions")
    st.markdown("- Follow up for more details")

    st.markdown("---")
    st.markdown("### 🗑️ Clear Chat")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# ─── Chat ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Welcome message
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div style="text-align:center; padding: 3em; color: #aaa;">
        <div style="font-size:3em;">🧠</div>
        <p style="font-size:1.2em; font-weight:600; color:#555;">Welcome to RAG Copilot</p>
        <p>Upload your documents and start asking questions!</p>
    </div>
    """, unsafe_allow_html=True)

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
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