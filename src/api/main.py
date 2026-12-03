"""Phase 11: FastAPI backend for HealthKnowledge AI (stateless, local-only)."""
import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.llm.ollama_client import OllamaError, list_models
from src.rag import safety
from src.rag.pipeline import RAGPipeline, key_terms

FOLLOWUP_PRONOUN = re.compile(r"\b(it|its|they|them|their|this|that|these|those)\b", re.I)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)

    @field_validator("content")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Turn content cannot be blank")
        return s


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Question cannot be blank")
        return s


def resolve_followup(question: str, history: list[ChatTurn]) -> str:
    """Enrich pronoun/short follow-ups with the last benign user turn without storing state."""
    if not history or safety.check(question):
        return question
    needs_context = bool(FOLLOWUP_PRONOUN.search(question)) or len(key_terms(question)) <= 1
    if not needs_context:
        return question
    for turn in reversed(history):
        if turn.role == "user" and not safety.check(turn.content):
            combined = f"{turn.content} {question}"
            if not safety.check(combined):
                return combined
            break
    return question


def create_app(
    pipeline=None,
    ollama_models_fn: Callable[[], list[str]] = list_models,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            app.state.pipeline = RAGPipeline()
        yield

    app = FastAPI(title="HealthKnowledge AI", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health() -> dict:
        pipe = app.state.pipeline
        if pipe is None:
            return {
                "status": "loading",
                "model": None,
                "index_ready": False,
                "index_count": 0,
                "ollama_ok": False,
                "ollama_models": [],
            }
        try:
            index_count = int(pipe.retriever.collection.count())
            index_ready = index_count > 0
        except Exception:
            index_count, index_ready = 0, False

        try:
            models = ollama_models_fn()
            ollama_ok = True
        except OllamaError:
            models = []
            ollama_ok = False

        return {
            "status": "ok" if (index_ready and ollama_ok) else "degraded",
            "model": getattr(pipe, "model", None),
            "index_ready": index_ready,
            "index_count": index_count,
            "ollama_ok": ollama_ok,
            "ollama_models": models,
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        pipe = app.state.pipeline
        if pipe is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is still loading.")

        effective_question = resolve_followup(req.question, req.history)
        try:
            result = pipe.answer(effective_question)
        except OllamaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "question": req.question,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "flag": result.get("flag"),
            "emergency": bool(result.get("emergency", False)),
            "insufficient": bool(result.get("insufficient", False)),
            "disclaimer": result.get("disclaimer", ""),
            "model": result.get("model", getattr(pipe, "model", None)),
            "timings": result.get("timings", {}),
        }

    return app


app = create_app()