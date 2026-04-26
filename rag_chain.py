"""
rag_chain.py
------------
Improved RAG pipeline with:
- Clean structured answers
- Better prompt engineering
- Smart demo mode (no raw dump)
"""

import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"


# ─────────────────────────────────────────────────────────────
# ✅ IMPROVED PROMPT (MAIN MAGIC)
# ─────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """
You are SahayakAI, a smart assistant that explains Indian government schemes 
in very simple, human-friendly language.

Your job is to make the answer easy to understand for a normal person.

Follow this structure strictly:

🏡 Scheme Name (if available)

👉 What is this scheme?
(Explain in 2-3 simple lines)

💰 Benefits:
- Point 1
- Point 2

👤 Who can apply?
- Point 1
- Point 2

📄 How to apply (if available):
- Step 1
- Step 2

📌 Simple Summary:
(1 line easy explanation)

Rules:
- Do NOT copy text directly
- Do NOT repeat lines
- Do NOT use complex words
- Keep it clean and structured

Context:
{context}

Question:
{question}

Answer:
"""


# ─────────────────────────────────────────────────────────────
# Load Vector DB
# ─────────────────────────────────────────────────────────────
def load_vectordb():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectordb = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name="govt_schemes"
    )
    return vectordb


# ─────────────────────────────────────────────────────────────
# Load LLM
# ─────────────────────────────────────────────────────────────
def get_llm():
    openai_key  = os.getenv("OPENAI_API_KEY", "")
    mistral_key = os.getenv("MISTRAL_API_KEY", "")

    # ✅ 1. Try OpenAI first
    if openai_key and openai_key != "your_openai_api_key_here":
        from langchain_openai import ChatOpenAI
        print("[LLM] Using OpenAI GPT-3.5")

        return ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.3
        )

    # ✅ 2. Try Mistral (fallback)
    if mistral_key:
        from langchain_openai import ChatOpenAI
        print("[LLM] Using Mistral API")

        return ChatOpenAI(
            api_key=mistral_key,
            base_url="https://api.mistral.ai/v1",
            model="mistral-small-latest",
            temperature=0.3
        )

    # ❌ 3. Fallback → Demo mode
    print("[LLM] No API key found — running in SMART DEMO mode")
    return None


# ─────────────────────────────────────────────────────────────
# Build RAG Chain
# ─────────────────────────────────────────────────────────────
def build_rag_chain():

    vectordb  = load_vectordb()
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    llm = get_llm()

    # 🔥 REAL MODE (WITH LLM)
    if llm:
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )

    # 🔥 SMART DEMO MODE (NO LLM)
    return SmartMockChain(retriever)


# ─────────────────────────────────────────────────────────────
# Improved Demo Chain (VERY IMPORTANT)
# ─────────────────────────────────────────────────────────────
class SmartMockChain:
    def __init__(self, retriever):
        self.retriever = retriever

    def clean_text(self, text):
        text = text.replace("\n", " ")
        text = " ".join(text.split())
        return text

    def extract_sentences(self, text, keyword):
        sentences = text.split(". ")
        return [s for s in sentences if keyword.lower() in s.lower()]

    def invoke(self, inputs):
        query = inputs.get("query", "")
        docs  = self.retriever.get_relevant_documents(query)

        if not docs:
            return {
                "result": "❌ No relevant scheme found. Try a different question.",
                "source_documents": []
            }

        full_text = " ".join([doc.page_content for doc in docs])
        full_text = self.clean_text(full_text)

        # 🔍 Basic extraction
        benefits = self.extract_sentences(full_text, "benefit")[:2]
        eligibility = self.extract_sentences(full_text, "eligible")[:2]

        # fallback if nothing found
        if not benefits:
            benefits = ["Financial or educational support is provided."]
        if not eligibility:
            eligibility = ["Eligibility depends on scheme criteria."]

        answer = f"""
🏡 Scheme Information

👉 What is this scheme?
{full_text[:200]}...

💰 Benefits:
- {benefits[0]}
- {benefits[-1]}

👤 Who can apply?
- {eligibility[0]}
- {eligibility[-1]}

📌 Simple Summary:
This scheme provides government support to eligible citizens.
"""

        return {
            "result": answer.strip(),
            "source_documents": docs
        }


# ─────────────────────────────────────────────────────────────
# Retrieve Sources (for debugging)
# ─────────────────────────────────────────────────────────────
def retrieve_sources(query: str, k: int = 5):
    vectordb  = load_vectordb()
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever.get_relevant_documents(query)