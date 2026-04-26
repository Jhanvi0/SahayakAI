"""
ingest.py
---------
Run this ONCE to load all scheme PDFs into ChromaDB.

Usage:
    python ingest.py

Place your scheme PDFs inside the ./data/schemes/ folder before running.
Sample PDFs to download (free):
  - https://pmay-urban.gov.in (PM Awas Yojana)
  - https://myscheme.gov.in (multiple schemes)
  - https://pmjdy.gov.in (Jan Dhan Yojana)
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

SCHEMES_DATA_PATH = os.getenv("SCHEMES_DATA_PATH", "./data/schemes")
CHROMA_DB_PATH    = os.getenv("CHROMA_DB_PATH", "./chroma_db")
EMBED_MODEL       = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    """Load all PDFs from the schemes folder."""
    print(f"[1/4] Loading PDFs from: {SCHEMES_DATA_PATH}")
    loader = PyPDFDirectoryLoader(SCHEMES_DATA_PATH)
    docs = loader.load()
    print(f"      Loaded {len(docs)} pages from PDFs.")
    return docs


def chunk_documents(docs):
    """Split documents into overlapping chunks for better retrieval."""
    print("[2/4] Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # ~500 characters per chunk
        chunk_overlap=100,     # 100 char overlap so context isn't lost
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"      Created {len(chunks)} chunks.")
    return chunks


def embed_and_store(chunks):
    """Embed chunks using sentence-transformers and store in ChromaDB."""
    print(f"[3/4] Loading embedding model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print(f"[4/4] Storing {len(chunks)} chunks in ChromaDB at: {CHROMA_DB_PATH}")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name="govt_schemes"
    )
    print(f"\n✅ Done! Vector database saved at {CHROMA_DB_PATH}")
    print(f"   Total chunks stored: {vectordb._collection.count()}")
    return vectordb


def main():
    os.makedirs(SCHEMES_DATA_PATH, exist_ok=True)
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)

    # Check if PDFs exist
    pdfs = [f for f in os.listdir(SCHEMES_DATA_PATH) if f.endswith(".pdf")]
    if not pdfs:
        print(f"\n⚠️  No PDFs found in {SCHEMES_DATA_PATH}/")
        print("    Please add government scheme PDFs to that folder and run again.")
        print("    Example sources:")
        print("    - https://myscheme.gov.in")
        print("    - https://pmay-urban.gov.in")
        print("    - https://pmjdy.gov.in")
        return

    print(f"\n📄 Found {len(pdfs)} PDF(s): {', '.join(pdfs)}\n")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    embed_and_store(chunks)


if __name__ == "__main__":
    main()
