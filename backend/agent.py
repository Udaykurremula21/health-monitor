from datetime import datetime, timedelta, timezone
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from db import SessionLocal, VitalReading, vector_store


@tool
def get_recent_vitals(user_id: str, days: int = 7) -> str:
    """Fetch a patient's blood glucose and blood pressure readings from the last N days."""
    db = SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        readings = (
            db.query(VitalReading)
            .filter(VitalReading.user_id == user_id, VitalReading.recorded_at >= cutoff)
            .order_by(VitalReading.recorded_at.desc())
            .all()
        )
        if not readings:
            return f"No vitals found for user {user_id} in the last {days} days."

        lines = [
            f"- {r.recorded_at.strftime('%Y-%m-%d %H:%M')}: "
            f"Glucose={r.glucose_mg_dl} mg/dL, BP={r.systolic_bp}/{r.diastolic_bp} mmHg "
            f"({r.notes or 'no notes'})"
            for r in readings
        ]
        return "\n".join(lines)
    finally:
        db.close()


@tool
def log_vital_reading(
    user_id: str,
    glucose_mg_dl: float | None = None,
    systolic_bp: int | None = None,
    diastolic_bp: int | None = None,
    notes: str = "",
) -> str:
    """Log a new blood glucose or blood pressure reading for a patient into PostgreSQL."""
    db = SessionLocal()
    try:
        reading = VitalReading(
            user_id=user_id,
            glucose_mg_dl=glucose_mg_dl,
            systolic_bp=systolic_bp,
            diastolic_bp=diastolic_bp,
            notes=notes,
        )
        db.add(reading)
        db.commit()
        return "Vital reading saved successfully."
    finally:
        db.close()


@tool
def search_medical_reports(user_id: str, query: str) -> str:
    """Search a patient's uploaded medical reports (PDFs) by meaning using pgvector RAG."""
    results = vector_store.similarity_search(
        query=query,
        k=4,
        filter={"user_id": user_id},
    )
    if not results:
        return "No relevant excerpts found in the patient's uploaded medical reports."
    return "\n\n".join(
        f"[{doc.metadata.get('filename', 'report')}]: {doc.page_content}"
        for doc in results
    )


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

SYSTEM_PROMPT = (
    "You are a helpful AI health monitoring assistant for diabetes and hypertension patients. "
    "Always use your tools to check the patient's vitals and uploaded medical reports before answering. "
    "Keep advice clear, grounded in their actual data, and remind them to consult a doctor for medical decisions."
)

health_agent = create_agent(
    model=llm,
    tools=[get_recent_vitals, log_vital_reading, search_medical_reports],
    system_prompt=SYSTEM_PROMPT,
)