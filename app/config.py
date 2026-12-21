import os
from dotenv import load_dotenv

load_dotenv(override=True)
LLM_MODEL = os.getenv("LLM_MODEL", "openai:gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
COLLECTION = "company_docs"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))
TOP_K = int(os.getenv("TOP_K", 4))
# chunks scoring below this (cosine similarity, 0-1) are treated as "not relevant"
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", 0.2))

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
