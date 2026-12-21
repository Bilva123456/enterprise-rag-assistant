# Enterprise RAG Document Assistant

A question-answering API that answers from uploaded company documents and cites its sources.

**Stack:** Python, FastAPI, LangChain, ChromaDB, Sentence Transformers, Google Gemini

## How it works
1. Uploaded documents are split into overlapping chunks (800 characters, 120 overlap).
2. Chunks are embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB.
3. A question retrieves the most relevant chunks; weak matches are dropped.
4. The LLM answers from those chunks only and cites them as [1], [2].

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your GOOGLE_API_KEY
python -m uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs, upload a file with `POST /documents`, then use `POST /ask`.

## Example
Question: "How many sick leave days do I get?" (using `sample_docs/leave_policy.md`)

Answer: "You get 12 days of paid sick leave per year [1]."

A question the document does not cover, such as "What is the CEO salary?", returns
"I couldn't find this in the uploaded documents."

## Screenshots
![Answer with citation](docs/answer.png)
![Refusal](docs/refusal.png)
