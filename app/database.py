import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "predictions.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Creates the predictions table if it doesn't exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(text: str, sentiment: str, confidence: float):
    """Saves a single prediction to SQLite."""
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions (text, sentiment, confidence, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (text, sentiment, confidence, timestamp),
        )
        conn.commit()


def get_recent_predictions(limit: int = 20):
    """Returns the most recent predictions from SQLite."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, text, sentiment, confidence, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]