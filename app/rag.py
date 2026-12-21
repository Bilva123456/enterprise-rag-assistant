"""Retrieve relevant chunks, build a grounded prompt, call the LLM, return answer + citations."""
import re
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

from app import config
from app.vectorstore import get_vectorstore

SYSTEM_PROMPT = """You are an assistant that answers questions about a company's internal documents.

Rules:
1. Use ONLY the numbered context passages below. Do not use outside knowledge.
2. After every claim, cite the passage(s) that support it like [1] or [2][3].
3. If the context does not contain the answer, reply exactly: "I couldn't find this in the uploaded documents." Do not guess.
4. Be concise and factual.

Context:
{context}"""

prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

NOT_FOUND = "I couldn't find this in the uploaded documents."


@lru_cache(maxsize=1)
def get_llm():
    return init_chat_model(config.LLM_MODEL, temperature=0)


def retrieve(question: str, top_k: int):
    """Return [(Document, relevance_score)] above the relevance threshold."""
    results = get_vectorstore().similarity_search_with_relevance_scores(question, k=top_k)
    return [(doc, score) for doc, score in results if score >= config.MIN_RELEVANCE]


def format_context(hits) -> str:
    blocks = []
    for i, (doc, _) in enumerate(hits, start=1):
        m = doc.metadata
        blocks.append(f"[{i}] (source: {m['source']}, page {m.get('page', 1)})\n{doc.page_content}")
    return "\n\n".join(blocks)


def answer_question(question: str, top_k: int | None = None) -> dict:
    hits = retrieve(question, top_k or config.TOP_K)

    # No relevant chunks -> don't even call the LLM (cheaper, and no chance to hallucinate)
    if not hits:
        return {"answer": NOT_FOUND, "sources": []}

    messages = prompt.format_messages(context=format_context(hits), question=question)
    answer = get_llm().invoke(messages).text

    # keep only the passages the model actually cited
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    sources = []
    for i, (doc, score) in enumerate(hits, start=1):
        if cited and i not in cited:
            continue
        sources.append(
            {
                "ref": i,
                "source": doc.metadata["source"],
                "page": doc.metadata.get("page", 1),
                "relevance": round(score, 3),
                "snippet": doc.page_content[:300],
            }
        )
    return {"answer": answer, "sources": sources}
