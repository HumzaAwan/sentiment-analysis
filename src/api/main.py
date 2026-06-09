import time
import sqlite3
import numpy as np
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from src.api.schemas import PredictRequest, PredictResponse, HealthResponse
from src.api.database import init_db, log_prediction
from src.models.ml_model import MLSentimentModel
from src.models.dl_model import DLSentimentModel
from src.preprocessing.cleaner import clean_text

# Global model instances
ml_model: MLSentimentModel = None
dl_model: DLSentimentModel = None

LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}
LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL_CODES = {"negative": -1, "neutral": 0, "positive": 1}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_model, dl_model

    print("Loading models...")
    init_db()

    ml_model = MLSentimentModel()
    ml_model.load()
    print("ML model loaded.")

    dl_model = DLSentimentModel()
    dl_model.load()
    print("DL model loaded.")

    yield
    print("Shutting down...")


app = FastAPI(
    title="Sentiment Analysis API",
    description="Dual-model sentiment analysis: Classical ML (TF-IDF + LR) and Deep Learning (Twitter-RoBERTa)",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/healthcheck", response_model=HealthResponse)
def healthcheck():
    db_ok = True
    try:
        conn = sqlite3.connect("models/logs/predictions.db")
        conn.close()
    except Exception:
        db_ok = False

    return HealthResponse(
        status="healthy",
        ml_model_loaded=ml_model is not None,
        dl_model_loaded=dl_model is not None,
        db_connected=db_ok,
        version="1.0.0"
    )


@app.post("/predict-ml", response_model=PredictResponse)
def predict_ml(request: PredictRequest):
    if not ml_model:
        raise HTTPException(status_code=503, detail="ML model not loaded")

    cleaned = clean_text(request.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text is empty after cleaning")

    start = time.time()
    pred = ml_model.predict([cleaned])[0]
    proba = ml_model.predict_proba([cleaned])[0]
    inference_ms = (time.time() - start) * 1000

    sentiment_str = LABEL_MAP[int(pred)]
    confidence = float(np.max(proba))
    probabilities = {name: float(p) for name, p in zip(LABEL_NAMES, proba)}

    log_prediction(
        input_text=request.text,
        model_used="ML_TF-IDF_LR",
        prediction=sentiment_str,
        confidence=confidence,
        inference_time_ms=round(inference_ms, 3)
    )

    return PredictResponse(
        text=request.text,
        sentiment=sentiment_str,
        sentiment_code=int(pred),
        confidence=confidence,
        probabilities=probabilities,
        model_used="TF-IDF + Logistic Regression",
        inference_time_ms=round(inference_ms, 3)
    )


@app.post("/predict-dl", response_model=PredictResponse)
def predict_dl(request: PredictRequest):
    if not dl_model:
        raise HTTPException(status_code=503, detail="DL model not loaded")

    cleaned = clean_text(request.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text is empty after cleaning")

    start = time.time()
    pred = dl_model.predict([cleaned])[0]
    proba = dl_model.predict_proba([cleaned])[0]
    inference_ms = (time.time() - start) * 1000

    sentiment_str = LABEL_MAP[int(pred)]
    confidence = float(np.max(proba))
    probabilities = {name: float(p) for name, p in zip(LABEL_NAMES, proba)}

    log_prediction(
        input_text=request.text,
        model_used="DL_Twitter_RoBERTa",
        prediction=sentiment_str,
        confidence=confidence,
        inference_time_ms=round(inference_ms, 3)
    )

    return PredictResponse(
        text=request.text,
        sentiment=sentiment_str,
        sentiment_code=int(pred),
        confidence=confidence,
        probabilities=probabilities,
        model_used="Twitter-RoBERTa Fine-tuned",
        inference_time_ms=round(inference_ms, 3)
    )
