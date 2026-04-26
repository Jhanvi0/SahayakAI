"""
app.py
------
Streamlit UI for the Government Scheme Finder.

Run with:
    streamlit run app.py
"""


import os
import streamlit as st
from rag_chain import build_rag_chain, retrieve_sources
from evaluate import evaluate_response

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SahayakAI — Smart Government Scheme Assistant",
    page_icon="",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FF6B35;
    }
    .subtitle {
        font-size: 1rem;
        color: #888;
        margin-bottom: 1.5rem;
    }
    .answer-box {
        background: #f0f7ff;
        border-left: 5px solid #1976D2;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        color: #000;
    }
    .source-box {
        background: #f9f9f9;
        border: 1px solid #ddd;
        padding: 0.8rem;
        border-radius: 6px;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🇮🇳 SahayakAI — Smart Government Scheme Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Find Indian Government Schemes you are eligible for — ask in plain language.</div>', unsafe_allow_html=True)

# ── Load RAG chain ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_chain():
    return build_rag_chain()

chain = load_chain()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    show_sources = st.toggle("Show source documents", value=True)
    show_eval    = st.toggle("Show evaluation scores", value=False)
    top_k        = st.slider("Number of chunks to retrieve (k)", 3, 10, 5)

    st.divider()
    st.markdown("### 💡 Sample Questions")

    sample_questions = [
        "What benefits are provided under the Kanya Saksharta Protsahan Yojana?",
        "Who is eligible for the National Overseas Scholarship for Students with Disabilities?",
        "What financial support is given under the Research Scholarship for Disabled Students?"
    ]

    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["user_query"] = q

    st.divider()
    st.markdown("### 📂 Add Schemes")
    st.markdown("""
    Place PDF files in `./data/schemes/` then run:
    ```
    python ingest.py
    ```
    """)

# ── Chat History ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Query Input ───────────────────────────────────────────────────────────────
query = st.text_input(
    "Ask about any government scheme:",
    placeholder="e.g. Am I eligible for PM Awas Yojana if I earn ₹3 lakh per year?",
    value=st.session_state.get("user_query", ""),
)

col1, col2 = st.columns([1, 5])

with col1:
    search_btn = st.button("🔍 Find Schemes", type="primary", use_container_width=True)

with col2:
    if st.button("🗑️ Clear History"):
        st.session_state.chat_history = []
        st.rerun()

# ── Run Query ────────────────────────────────────────────────────────────────
if search_btn and query.strip():
    with st.spinner("Searching schemes..."):
        try:
            result = chain.invoke({"query": query})
            answer = result.get("result", "No answer found.")
            sources = result.get("source_documents", [])

            st.session_state.chat_history.append({
                "query": query,
                "answer": answer,
                "sources": sources
            })

        except Exception as e:
            st.error(f"Error: {e}")

# ── Display Chat (ChatGPT Style 🔥) ───────────────────────────────────────────

for item in reversed(st.session_state.chat_history):
    with st.chat_message("user"):
        st.write(item["query"])

    with st.chat_message("assistant"):
        st.markdown(item["answer"])

        st.divider()

        # Sources
        if show_sources and item["sources"]:
            with st.expander("📄 View Sources"):
                for i, doc in enumerate(item["sources"]):
                    source_name = doc.metadata.get("source", "Unknown")
                    page_num = doc.metadata.get("page", "?")

                    st.markdown(f"""
                    <div class="source-box">
                    <b>Source {i+1}:</b> {os.path.basename(source_name)} — Page {page_num}<br><br>
                    {doc.page_content[:300]}...
                    </div>
                    """, unsafe_allow_html=True)

        # Evaluation
        if show_eval:
            scores = evaluate_response(item['query'], item['answer'], item['sources'])
            c1, c2, c3 = st.columns(3)
            c1.metric("Recall@K", f"{scores['recall_at_k']:.2f}")
            c2.metric("Answer Length", scores['answer_length'])
            c3.metric("Sources Used", scores['sources_retrieved'])