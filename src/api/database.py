import sqlite3
import os
from datetime import datetime

DB_PATH = "models/logs/predictions.db"


def init_db():
    """Create predictions table if it doesn't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_text TEXT NOT NULL,
            model_used TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL,
            inference_time_ms REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(input_text: str, model_used: str, prediction: str,
                   confidence: float, inference_time_ms: float):
    """Insert a prediction record into SQLite."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions (timestamp, input_text, model_used, prediction, confidence, inference_time_ms)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        input_text,
        model_used,
        prediction,
        confidence,
        inference_time_ms
    ))
    conn.commit()
    conn.close()


def get_all_logs(limit: int = 100) -> list:
    """Retrieve recent prediction logs."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM predictions ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows
