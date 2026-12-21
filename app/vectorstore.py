from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app import config


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
        # cosine so relevance scores are easy to read (1 = identical)
        collection_metadata={"hnsw:space": "cosine"},
    )
