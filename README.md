# 🇮🇳 SahayakAI — Government Scheme Finder

A RAG-based (Retrieval-Augmented Generation) system that helps Indian citizens
find government schemes they are eligible for — just ask in plain English.

---

## 🏗️ Project Structure

```
scheme_finder/
├── app.py              ← Streamlit UI (run this to use the app)
├── ingest.py           ← Load PDFs → chunk → embed → store in ChromaDB
├── rag_chain.py        ← RAG pipeline: retrieve + LLM answer
├── evaluate.py         ← BLEU, ROUGE-L, Recall@K evaluation
├── requirements.txt    ← All dependencies
├── .env.example        ← Rename to .env and add your API key
├── data/
│   └── schemes/        ← PUT YOUR PDF FILES HERE
└── chroma_db/          ← Auto-created after running ingest.py
```

---

## ⚙️ Setup (Step by Step)

### Step 1 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Configure API key
```bash
cp .env.example .env
```
Open `.env` and add **one** of:
- `OPENAI_API_KEY` (get from platform.openai.com — costs ~$0.002/query)
- `HUGGINGFACEHUB_API_TOKEN` (get from huggingface.co — **free**)

> 💡 No API key? The app still works in **demo mode** — it shows retrieved chunks directly.

### Step 4 — Add scheme PDFs
Place PDF files inside `data/schemes/`. Suggested sources:
- https://www.myscheme.gov.in (download scheme detail PDFs)
- https://pmay-urban.gov.in
- https://pmjdy.gov.in
- https://pmkisan.gov.in
- Any state government scheme portal

### Step 5 — Ingest PDFs into ChromaDB
```bash
python ingest.py
```
This runs **once**. Re-run if you add new PDFs.

### Step 6 — Launch the app
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🧪 Run Evaluation
```bash
python evaluate.py
```
Outputs BLEU, ROUGE-L, and Recall@K scores. Results saved to `evaluation_report.json`.

---

## 🗺️ Architecture

```
User Query
    │
    ▼
Embedding Model (sentence-transformers/all-MiniLM-L6-v2)
    │
    ▼
ChromaDB Vector Store ◄── PDFs ──► ingest.py (runs once)
    │  (HNSW retrieval, top-5 chunks)
    ▼
LangChain RetrievalQA
    │
    ▼
LLM (OpenAI / HuggingFace Mistral)
    │
    ▼
Answer in plain English + Source citations
```

---

## 📊 Course Outcomes Covered

| CO  | How |
|-----|-----|
| CO1 | Applications of GenAI — real-world scheme assistant |
| CO2 | LLM architecture — using GPT / Mistral via LangChain |
| CO3 | RAG pipeline + vector DB + PEFT concepts |
| CO5 | Evaluation with BLEU, ROUGE, Recall@K |
| CO6 | Agentic AI discussion in the report |

---

## 💡 Ideas to Extend (for higher marks)
- Add multilingual support (Hindi, Marathi) using translation
- Fine-tune a small model on scheme Q&A pairs using LoRA (CO3)
- Add a voice input feature with Whisper
- Deploy on Hugging Face Spaces (free hosting)
- Add a "Compare Schemes" feature

---