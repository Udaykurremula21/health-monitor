import io
import importlib
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

def _load_pdf_reader():
    """Load the PDF parser without making the API fail at startup if it is absent."""
    for module_name in ("pypdf", "PyPDF2"):
        try:
            module = importlib.import_module(module_name)
            return getattr(module, "PdfReader")
        except (ImportError, AttributeError):
            continue
    return None

PdfReader = _load_pdf_reader()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from db import init_db, SessionLocal, VitalReading, vector_store
from agent import health_agent

app = FastAPI(title="AI Health Monitor API")


@app.on_event("startup")
def on_startup():
    init_db()


class VitalInput(BaseModel):
    user_id: str
    glucose_mg_dl: float | None = None
    systolic_bp: int | None = None
    diastolic_bp: int | None = None
    notes: str | None = None


class ChatInput(BaseModel):
    user_id: str
    message: str


@app.post("/vitals")
def add_vital(data: VitalInput):
    db = SessionLocal()
    try:
        reading = VitalReading(**data.model_dump())
        db.add(reading)
        db.commit()
        db.refresh(reading)
        return {"status": "saved", "id": reading.id}
    finally:
        db.close()


@app.get("/vitals/{user_id}")
def list_vitals(user_id: str):
    db = SessionLocal()
    try:
        rows = (
            db.query(VitalReading)
            .filter(VitalReading.user_id == user_id)
            .order_by(VitalReading.recorded_at.desc())
            .limit(30)
            .all()
        )
        return rows
    finally:
        db.close()


@app.post("/upload-report")
async def upload_report(user_id: str = Form(...), file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    if PdfReader is None:
        raise HTTPException(status_code=503, detail="PDF parsing support is not installed.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()

    if not full_text:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(full_text)

    docs = [
        Document(
            page_content=chunk,
            metadata={"user_id": user_id, "filename": file.filename},
        )
        for chunk in chunks
    ]
    vector_store.add_documents(docs)
    return {"status": "indexed", "filename": file.filename, "chunks_stored": len(docs)}


@app.post("/chat")
async def chat(data: ChatInput):
    prompt = f"Patient user_id: {data.user_id}\nQuestion: {data.message}"
    result = await health_agent.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]}
    )
    return {"reply": result["messages"][-1].content}