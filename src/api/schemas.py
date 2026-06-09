from pydantic import BaseModel
from typing import Optional


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    text: str
    sentiment: str           # "positive", "neutral", "negative"
    sentiment_code: int      # 1, 0, -1
    confidence: float
    probabilities: dict      # {"negative": 0.1, "neutral": 0.2, "positive": 0.7}
    model_used: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    ml_model_loaded: bool
    dl_model_loaded: bool
    db_connected: bool
    version: str
