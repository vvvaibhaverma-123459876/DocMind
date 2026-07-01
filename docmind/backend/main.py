from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from shared.config import get_settings
from shared.documents import extract_text, token_chunks
from shared.llm import llm_client
from shared.schemas import QueryResponse, RetrievedChunk
from shared.vector_store import LocalVectorStore
import shutil
import uuid


app = FastAPI(title="DocMind API", version="1.0.0")
settings = get_settings()
app_dir = settings.data_dir / "docmind"
uploads_dir = app_dir / "uploads"
uploads_dir.mkdir(parents=True, exist_ok=True)
store = LocalVectorStore(app_dir / "vectors.json")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only PDF, txt, and md files are supported.")
    document_id = str(uuid.uuid4())
    destination = uploads_dir / f"{document_id}{suffix}"
    with destination.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)

    texts, metadata = [], []
    for page in extract_text(destination):
        for idx, chunk in enumerate(token_chunks(page["text"], 500, 50)):
            texts.append(chunk)
            metadata.append(
                {
                    "document_id": document_id,
                    "filename": file.filename,
                    "page": page["page"],
                    "chunk_index": idx,
                }
            )
    if not texts:
        raise HTTPException(status_code=422, detail="No text could be extracted from the document.")
    store.add(texts, metadata)
    return {"document_id": document_id, "filename": file.filename, "chunks": len(texts)}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    hits = store.query(request.question, request.top_k)
    evidence = "\n".join(
        f"[source {idx} | page {hit['metadata'].get('page')}] {hit['text']}" for idx, hit in enumerate(hits, start=1)
    )
    prompt = (
        "Answer the question using only the cited sources below. "
        "Every factual sentence must include a source marker like [source 1]. "
        "If the answer is unsupported, say so.\n\n"
        f"Question: {request.question}\n\nSources:\n{evidence}"
    )
    answer = llm_client.complete(prompt, "You are DocMind, a citation-first document assistant.")
    return QueryResponse(
        answer=answer,
        citations=[RetrievedChunk(text=hit["text"], score=hit["score"], metadata=hit["metadata"]) for hit in hits],
    )


@app.get("/documents")
def documents():
    return store.documents()


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    deleted = store.delete_document(document_id)
    return {"document_id": document_id, "deleted_chunks": deleted}

