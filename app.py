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
        background-color: #1a1a1a;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #333;
    }

    /* All text */
    p, span, label, div {
        color: #ececec !important;
    }

    h1, h2, h3 {
        color: #ffffff !important;
    }

    /* Chat messages - user */
    [data-testid="stChatMessage"] {
        background-color: #2a2a2a;
        border-radius: 12px;
        border: 1px solid #333;
        margin-bottom: 8px;
    }

    /* Input box */
    [data-testid="stChatInput"] textarea {
        background-color: #2a2a2a !important;
        color: white !important;
        border: 1px solid #444 !important;
        border-radius: 12px !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: #2a2a2a;
        border-radius: 8px;
        border: 1px dashed #555;
        padding: 1em;
    }

    /* Buttons */
    .stButton > button {
        background-color: #6C63FF;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5em 1.5em;
        font-weight: 600;
        width: 100%;
        margin-top: 0.5em;
    }

    .stButton > button:hover {
        background-color: #5a52e0;
        color: white;
    }

    /* Source tags */
    code {
        background-color: #2a2a2a !important;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85em;
        color: #6C63FF !important;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #333;
        margin: 1em 0;
    }

    /* Success message */
    .stSuccess {
        background-color: #1a3a1a !important;
        color: #4caf50 !important;
        border-radius: 8px;
    }

    /* Spinner */
    .stSpinner {
        color: #6C63FF !important;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────
col1, col2 = st.columns([1, 8])
with col1:
    st.markdown("## 🧠")
with col2:
    st.markdown("# RAG Copilot")
    st.markdown("##### Ask questions from your uploaded documents")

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
        st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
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
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# ─── Chat ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Welcome message
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div style="text-align:center; padding: 4em; color: #555;">
        <div style="font-size:4em;">🧠</div>
        <p style="font-size:1.4em; font-weight:700; color:#888;">
            Welcome to RAG Copilot
        </p>
        <p style="color:#555;">
            Upload your documents on the left and start asking questions!
        </p>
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