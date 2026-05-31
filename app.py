"""
DocuMind — Premium Streamlit Chatbot UI
=======================================
A production-grade conversational AI interface with:
- Glassmorphism dark-themed design
- Model preloading on startup (no lazy loading)
- Source attribution for retrieved documents
- Conversation memory management
- Strict absolute pathing for HF Spaces

Usage:
    streamlit run app.py
"""

import os
import sys
import streamlit as st

# ──────────────────────────────────────────────────────────────
# Page Configuration (MUST be first)
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind — AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Absolute Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

from rag_engine import DocuMindRAG

# ──────────────────────────────────────────────────────────────
# Premium CSS
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(160deg, #0a0a1a 0%, #0d1b2a 30%, #1b2838 60%, #0f172a 100%);
        font-family: 'Inter', sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero */
    .hero {
        text-align: center;
        padding: 1.5rem 1rem 1rem;
    }
    .hero h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff 0%, #7b2ff7 50%, #c471f5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #94a3b8;
        font-size: 1rem;
        font-weight: 300;
    }

    /* Glass Card */
    .glass {
        background: rgba(255,255,255,0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Chat Messages */
    .chat-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 1rem 0;
    }
    .msg {
        display: flex;
        gap: 12px;
        margin-bottom: 1.2rem;
        animation: fadeIn 0.4s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .msg-avatar {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
        flex-shrink: 0;
    }
    .msg-user .msg-avatar {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }
    .msg-bot .msg-avatar {
        background: linear-gradient(135deg, #00d2ff, #7b2ff7);
    }
    .msg-content {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 0.8rem 1.1rem;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.6;
        max-width: 80%;
    }
    .msg-user .msg-content {
        background: rgba(102,126,234,0.12);
        border-color: rgba(102,126,234,0.2);
    }

    /* Source chips */
    .source-chip {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 10px;
        margin: 2px 4px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        background: rgba(0,210,255,0.1);
        border: 1px solid rgba(0,210,255,0.2);
        color: #7dd3fc;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(10, 10, 26, 0.95);
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    /* Input */
    .stChatInput > div {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 14px !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00d2ff 0%, #7b2ff7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0,210,255,0.3) !important;
    }

    /* Stats card */
    .stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.8rem;
    }
    .stat-item {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 0.8rem;
        text-align: center;
    }
    .stat-item .val {
        font-size: 1.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-item .lbl {
        color: #94a3b8;
        font-size: 0.75rem;
        margin-top: 2px;
    }

    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(0,210,255,0.2); border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────
# Model Preloading (CRITICAL: No lazy loading)
# ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag_pipeline():
    """Initialize the complete RAG pipeline at startup."""
    hf_token = os.environ.get("HF_TOKEN")
    rag = DocuMindRAG(hf_token=hf_token)
    rag.initialize()
    return rag


with st.spinner("🧠 Initializing DocuMind AI — Loading knowledge base and building vector index..."):
    rag = load_rag_pipeline()

# ──────────────────────────────────────────────────────────────
# Session State
# ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0

# ──────────────────────────────────────────────────────────────
# Hero Header
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
    <h1>🧠 DocuMind</h1>
    <p>Context-aware AI assistant powered by Retrieval-Augmented Generation</p>
</div>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 DocuMind")
    st.markdown(
        """
    A RAG-powered chatbot that retrieves knowledge from a 
    vectorized document store and maintains conversation context.
    """
    )

    st.markdown("---")

    # Stats
    st.markdown("### 📊 Session Stats")
    st.markdown(
        f"""
    <div class="stat-grid">
        <div class="stat-item">
            <div class="val">{st.session_state.total_queries}</div>
            <div class="lbl">Queries</div>
        </div>
        <div class="stat-item">
            <div class="val">{len(st.session_state.messages)}</div>
            <div class="lbl">Messages</div>
        </div>
        <div class="stat-item">
            <div class="val">{len(rag.doc_store.chunks)}</div>
            <div class="lbl">Doc Chunks</div>
        </div>
        <div class="stat-item">
            <div class="val">5</div>
            <div class="lbl">Memory Window</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Clear chat
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        rag.clear_memory()

    st.markdown("---")
    st.markdown("### 💡 Try asking about:")
    suggestions = [
        "What is deep learning?",
        "How does RAG work?",
        "Tell me about space exploration",
        "What is quantum computing?",
        "Explain transfer learning",
    ]
    for s in suggestions:
        if st.button(s, key=f"sug_{hash(s)}", use_container_width=True):
            st.session_state["pending_query"] = s

    st.markdown("---")
    st.markdown("### 🛠️ Architecture")
    st.markdown(
        """
    - **Embeddings:** MiniLM-L6-v2  
    - **Index:** FAISS (Inner Product)  
    - **Memory:** 5-turn sliding window  
    - **Generation:** HF Inference API  
    """
    )

# ──────────────────────────────────────────────────────────────
# Chat Display
# ──────────────────────────────────────────────────────────────

# Display chat history using Streamlit native chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🧠"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            source_html = " ".join(
                [
                    f'<span class="source-chip">📄 {s["title"]} ({s["score"]:.0%})</span>'
                    for s in msg["sources"]
                ]
            )
            st.markdown(
                f'<div style="margin-top:8px;">{source_html}</div>',
                unsafe_allow_html=True,
            )

# ──────────────────────────────────────────────────────────────
# Chat Input & Processing
# ──────────────────────────────────────────────────────────────

# Handle sidebar suggestion clicks
pending = st.session_state.pop("pending_query", None)

user_input = st.chat_input("Ask DocuMind anything...")

# Use pending query if no direct input
query = user_input or pending

if query:
    # Display user message
    with st.chat_message("user", avatar="👤"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # Generate response
    with st.chat_message("assistant", avatar="🧠"):
        with st.spinner("Searching knowledge base..."):
            result = rag.ask(query)

        st.markdown(result["response"])

        # Show sources
        if result["sources"]:
            source_html = " ".join(
                [
                    f'<span class="source-chip">📄 {s["title"]} ({s["score"]:.0%})</span>'
                    for s in result["sources"]
                ]
            )
            st.markdown(
                f'<div style="margin-top:8px;">{source_html}</div>',
                unsafe_allow_html=True,
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["response"],
            "sources": result["sources"],
        }
    )
    st.session_state.total_queries += 1
    # NOTE: No st.rerun() here — Streamlit handles this natively (Phase 1 rule)
