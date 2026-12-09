"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    return tutor.stats


@app.post("/tutor")
def answer(req: TutorRequest):
    # Tutor.answer всегда возвращает валидный ответ: при сбое модели — шаблон на языке записи
    parsed, _ = tutor.answer(req.model_dump())
    return parsed.to_dict()
