import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.ingest import delete_document, ingest_file, list_documents
from app.rag import answer_question

app = FastAPI(title="Enterprise RAG Document Assistant", version="1.0.0")
Path(config.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Allowed types: {sorted(config.ALLOWED_EXTENSIONS)}")

    dest = Path(config.UPLOAD_DIR) / Path(file.filename).name  # .name blocks path tricks
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        n_chunks = ingest_file(dest)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"filename": dest.name, "chunks_indexed": n_chunks}


@app.get("/documents")
def documents():
    return list_documents()


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    delete_document(filename)
    (Path(config.UPLOAD_DIR) / Path(filename).name).unlink(missing_ok=True)
    return {"deleted": filename}


@app.post("/ask")
def ask(req: AskRequest):
    return answer_question(req.question, req.top_k)
