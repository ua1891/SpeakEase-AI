"""SpeakEase AI — FastAPI inference service (Week 3, Day 11).

Endpoints:
- GET  /health        : service status and loaded model availability
- POST /predict-word  : top-k next-word suggestions (LSTM with n-gram fallback)
- POST /generate      : top-k sentence suggestions (T5-Small with retrieval fallback)

Privacy & safety rules:
- Models are loaded ONCE on startup via FastAPI lifespan.
- Enforces 120-character input limit via Pydantic schema validation.
- Never logs or persists raw user input text.
- No automatic speech generation (speech confirmation happens client-side).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predict import MAX_INPUT_CHARS, SpeakEasePredictor

_predictor: SpeakEasePredictor | None = None


def get_predictor() -> SpeakEasePredictor:
    global _predictor
    if _predictor is None:
        _predictor = SpeakEasePredictor(load_baselines=True)
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once before accepting traffic
    get_predictor()
    yield


app = FastAPI(
    title="SpeakEase AI API",
    description=(
        "English AAC predictive communication assistant research prototype. "
        "Converts short keywords, symbol labels, and partial sentences into "
        "editable suggestions without storing raw user input."
    ),
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class PredictWordRequest(BaseModel):
    text: str = Field(
        default="",
        max_length=MAX_INPUT_CHARS,
        description="Partial English phrase (0–120 characters).",
    )
    top_k: int = Field(default=3, ge=1, le=5)


class GenerateRequest(BaseModel):
    text: str = Field(
        default="",
        max_length=MAX_INPUT_CHARS,
        description="Keywords, symbol labels, or partial sentence prefix (0–120 characters).",
    )
    task: Literal["expand_keywords", "complete_prefix"] = Field(
        default="expand_keywords",
        description="Task mode: expand_keywords or complete_prefix.",
    )
    top_k: int = Field(default=3, ge=1, le=5)


class PredictionResponse(BaseModel):
    suggestions: list[str]
    model_used: str
    latency_ms: float
    is_fallback: bool
    notice: str | None = None


class HealthResponse(BaseModel):
    status: str
    max_input_chars: int
    models: dict[str, bool]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and model availability (no user input logging)."""
    predictor = get_predictor()
    return HealthResponse(
        status="ok",
        max_input_chars=MAX_INPUT_CHARS,
        models=predictor.status(),
    )


@app.post("/predict-word", response_model=PredictionResponse)
def predict_word(payload: PredictWordRequest) -> PredictionResponse:
    """Predict top-k next words without logging raw user text."""
    try:
        predictor = get_predictor()
        result = predictor.predict_next_word(payload.text, top_k=payload.top_k)
        used = str(result["model_used"])
        is_fallback = "fallback" in used
        notice = None
        if not payload.text.strip():
            notice = "Type a starting word or tap a symbol for tailored next-word predictions."
        elif is_fallback:
            notice = "LSTM model unavailable; showing trigram baseline fallback."
        return PredictionResponse(
            suggestions=result["suggestions"],
            model_used=used,
            latency_ms=float(result["latency_ms"]),
            is_fallback=is_fallback,
            notice=notice,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Next-word prediction service temporarily unavailable.",
        ) from exc


@app.post("/generate", response_model=PredictionResponse)
def generate(payload: GenerateRequest) -> PredictionResponse:
    """Generate top-k complete sentence suggestions without logging raw user text."""
    try:
        predictor = get_predictor()
        result = predictor.generate_sentences(
            payload.text, task=payload.task, top_k=payload.top_k
        )
        used = str(result["model_used"])
        is_fallback = "fallback" in used
        notice = None
        if not payload.text.strip():
            notice = "Showing fixed quick phrases because the input is empty."
        elif used == "keyword_retrieval_fallback":
            notice = (
                "T5-Small checkpoint not found yet; showing keyword-retrieval baseline "
                "fallback. Add models/t5_small_aac/ to enable neural generation."
            )
        return PredictionResponse(
            suggestions=result["suggestions"],
            model_used=used,
            latency_ms=float(result["latency_ms"]),
            is_fallback=is_fallback,
            notice=notice,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Sentence generation service temporarily unavailable.",
        ) from exc
