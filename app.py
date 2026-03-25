import streamlit as st
from rag.pipeline import get_answer
from ingestion.loader import load_documents
from ingestion.chunker import chunk_documents
from vectorstore.store import build_vectorstore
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
    .stApp {
        background-color: #1a1a1a;
        font-family: 'Segoe UI', sans-serif;
    }
    [data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #333;
    }
    p, span, label, div {
        color: #ececec !important;
    }
    h1, h2, h3 {
        color: #ffffff !important;
    }
    [data-testid="stChatMessage"] {
        background-color: #2a2a2a;
        border-radius: 12px;
        border: 1px solid #333;
        margin-bottom: 8px;
    }
    [data-testid="stChatInput"] textarea {
        background-color: #2a2a2a !important;
        color: white !important;
        border: 1px solid #444 !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] {
        background-color: #2a2a2a;
        border-radius: 8px;
        border: 1px dashed #555;
        padding: 1em;
    }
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
    code {
        background-color: #2a2a2a !important;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85em;
        color: #6C63FF !important;
    }
    hr {
        border: none;
        border-top: 1px solid #333;
        margin: 1em 0;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"

# ─── Sidebar Navigation ────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 RAG Copilot")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Home", "📁 Upload", "💬 Chat", "📜 History", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

# ═══════════════════════════════════════════════════════════
# 🏠 HOME PAGE
# ═══════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style="text-align:center; padding: 3em;">
        <div style="font-size:5em;">🧠</div>
        <h1 style="font-size:3em; color:white;">RAG Copilot</h1>
        <p style="font-size:1.2em; color:#888;">
            Your AI-powered document assistant
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:#2a2a2a; padding:1.5em; border-radius:12px; text-align:center; border:1px solid #333;">
            <div style="font-size:2em;">📁</div>
            <h3>Upload</h3>
            <p style="color:#888;">Upload PDF, TXT or DOCX files</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#2a2a2a; padding:1.5em; border-radius:12px; text-align:center; border:1px solid #333;">
            <div style="font-size:2em;">🔍</div>
            <h3>Process</h3>
            <p style="color:#888;">AI builds your knowledge base</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background:#2a2a2a; padding:1.5em; border-radius:12px; text-align:center; border:1px solid #333;">
            <div style="font-size:2em;">💬</div>
            <h3>Chat</h3>
            <p style="color:#888;">Ask questions from documents</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div style="text-align:center; padding:1em;">
        <p style="color:#888;">Built with LangChain • ChromaDB • Groq LLM • Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# 📁 UPLOAD PAGE
# ═══════════════════════════════════════════════════════════
elif page == "📁 Upload":
    st.markdown("# 📁 Upload Documents")
    st.markdown("##### Upload your PDF or TXT files to build your knowledge base")
    st.divider()

    uploaded_files = st.file_uploader(
        "Drag and drop files here",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            st.markdown(f"📄 `{f.name}`")

        st.markdown("")
        if st.button("⚡ Process Documents"):
            with st.spinner("🔄 Building knowledge base..."):
                os.makedirs("./Data", exist_ok=True)
                for file in uploaded_files:
                    with open(f"./Data/{file.name}", "wb") as f:
                        f.write(file.getbuffer())

                docs = load_documents("./Data")
                chunks = chunk_documents(docs)
                build_vectorstore(chunks)
                st.session_state.docs_processed = True
                st.success("✅ Documents processed! Go to Chat page to ask questions.")

    if st.session_state.docs_processed:
        st.info("✅ Knowledge base is ready! Navigate to 💬 Chat to start asking questions.")

# ═══════════════════════════════════════════════════════════
# 💬 CHAT PAGE
# ═══════════════════════════════════════════════════════════
elif page == "💬 Chat":
    st.markdown("# 💬 Chat")
    st.markdown("##### Ask questions from your uploaded documents")
    st.divider()

    if not st.session_state.docs_processed:
        st.warning("⚠️ Please upload and process documents first! Go to 📁 Upload page.")
    else:
        if len(st.session_state.messages) == 0:
            st.markdown("""
            <div style="text-align:center; padding:3em; color:#555;">
                <div style="font-size:3em;">💬</div>
                <p style="font-size:1.2em; color:#888;">Ask your first question!</p>
            </div>
            """, unsafe_allow_html=True)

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
                    st.session_state.history.append({
                        "question": prompt,
                        "answer": answer,
                        "sources": sources
                    })

# ═══════════════════════════════════════════════════════════
# 📜 HISTORY PAGE
# ═══════════════════════════════════════════════════════════
elif page == "📜 History":
    st.markdown("# 📜 Chat History")
    st.markdown("##### All your previous questions and answers")
    st.divider()

    if not st.session_state.history:
        st.markdown("""
        <div style="text-align:center; padding:3em;">
            <div style="font-size:3em;">📜</div>
            <p style="color:#888;">No history yet. Start chatting first!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, item in enumerate(st.session_state.history):
            with st.expander(f"Q{i+1}: {item['question'][:60]}..."):
                st.markdown(f"**🙋 Question:** {item['question']}")
                st.markdown(f"**🤖 Answer:** {item['answer']}")
                if item['sources']:
                    st.markdown("**📚 Sources:**")
                    for source in item['sources']:
                        st.markdown(f"- `{source}`")

        st.divider()
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.messages = []
            st.rerun()

# ═══════════════════════════════════════════════════════════
# ℹ️ ABOUT PAGE
# ═══════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("# ℹ️ About RAG Copilot")
    st.divider()

    st.markdown("""
    <div style="background:#2a2a2a; padding:2em; border-radius:12px; border:1px solid #333;">
        <h3>🧠 What is RAG Copilot?</h3>
        <p style="color:#aaa;">
            RAG Copilot is an AI-powered document assistant that lets you upload
            documents and ask questions about them using advanced AI technology.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="background:#2a2a2a; padding:1.5em; border-radius:12px; border:1px solid #333;">
            <h3>🛠️ Tech Stack</h3>
            <p>• 🦜 LangChain</p>
            <p>• 🗄️ ChromaDB</p>
            <p>• 🤖 Groq LLM (Llama3)</p>
            <p>• 🎨 Streamlit</p>
            <p>• 🤗 HuggingFace Embeddings</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#2a2a2a; padding:1.5em; border-radius:12px; border:1px solid #333;">
            <h3>✨ Features</h3>
            <p>• 📁 Multi-document upload</p>
            <p>• 🔍 Semantic search</p>
            <p>• 💬 Conversational AI</p>
            <p>• 📜 Chat history</p>
            <p>• 📚 Source citations</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown("""
    <div style="text-align:center; padding:1em; color:#555;">
        <p>Built with ❤️ using LangChain + Groq + Streamlit</p>
    </div>
    """, unsafe_allow_html=True)