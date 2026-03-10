from pathlib import Path
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from pydantic import BaseModel

from app.ingest import (
    get_user_upload_dir,
    get_uploaded_files,
    ingest_all_files,
    normalize_user_id,
)
from app.agent_app import agent_answer
from app.ask import get_query_pipeline, reset_query_pipeline
from app.history import init_db, get_recent_history
from app import state


class AskRequest(BaseModel):
    user_id: str
    question: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("FastAPI starting...")
    init_db()
    print("Database initialized.")
    yield
    print("FastAPI shutting down...")


app = FastAPI(
    title="Haystack Multi-User File QA Backend",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"message": "Haystack Multi-User File QA Backend is running"}


@app.get("/files")
def list_files(user_id: str = Query(...)):
    uid = normalize_user_id(user_id)
    return {"user_id": uid, "files": get_uploaded_files(uid)}


@app.post("/files/upload")
def upload_file(
    user_id: str = Form(...),
    file: UploadFile = File(...),
):
    uid = normalize_user_id(user_id)
    upload_path = get_user_upload_dir(uid)

    filename = file.filename
    if not filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    ext = Path(filename).suffix.lower()
    allowed = {".pdf", ".docx", ".txt", ".xlsx"}
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {sorted(allowed)}",
        )

    save_path = upload_path / filename
    with save_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "File uploaded successfully",
        "user_id": uid,
        "filename": filename,
        "path": str(save_path),
    }


@app.post("/files/reindex")
def reindex_files(user_id: str = Query(...)):
    uid = normalize_user_id(user_id)
    ingest_all_files(uid)

    reset_query_pipeline(uid)
    state.query_pipelines[uid] = get_query_pipeline(uid)

    return {
        "message": "Reindex completed",
        "user_id": uid,
        "files": get_uploaded_files(uid),
    }


@app.get("/history/{user_id}")
def history(user_id: str):
    uid = normalize_user_id(user_id)
    rows = get_recent_history(uid, limit=20)
    return {
        "user_id": uid,
        "history": [
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            for row in rows
        ],
    }


@app.post("/ask")
def ask_question(payload: AskRequest):
    uid = normalize_user_id(payload.user_id)
    question = payload.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if uid not in state.query_pipelines:
        state.query_pipelines[uid] = get_query_pipeline(uid)

    answer, sources = agent_answer(uid, question)

    return {
        "user_id": uid,
        "question": question,
        "answer": answer,
        "sources": sources,
    }