import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.database import get_recent_predictions, init_db, save_prediction
from app.model import MODEL_METADATA, is_model_loaded, load_model, predict_texts

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts
    init_db()
    load_model()
    yield


app = FastAPI(
    title="Movie Review Sentiment Analysis API",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend calls from any origin during development/deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = ""


# 1. Health Check
@app.get("/api/health")
def health_check():
    return {
        "status": "ok" if is_model_loaded() else "error",
        "modelLoaded": is_model_loaded(),
        "modelName": MODEL_METADATA["modelName"],
    }


# 2. Predict Single Review
@app.post("/api/predict")
def predict_single(payload: PredictRequest):
    text = (payload.text or "").strip()

    if not text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")
    if len(text.split()) < 3:
        raise HTTPException(
            status_code=400, detail="Review text must contain at least 3 words."
        )
    if len(text) > 5000:
        raise HTTPException(
            status_code=400, detail="Review text cannot exceed 5,000 characters."
        )

    start_time = time.perf_counter()
    result = predict_texts([text])[0]
    processing_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    save_prediction(
        text=text,
        sentiment=result["sentiment"],
        confidence=result["confidence"],
    )

    return {
        "sentiment": result["sentiment"],
        "confidence": result["confidence"],
        "processingTimeMs": processing_time_ms,
    }


# 3. Batch Prediction (CSV Upload)
@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the CSV file.")

    if "review" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV file must contain a column named 'review'.",
        )

    reviews = df["review"].dropna().astype(str).str.strip()
    reviews = reviews[reviews != ""].tolist()

    if len(reviews) == 0:
        raise HTTPException(
            status_code=400, detail="The 'review' column contains no valid reviews."
        )
    if len(reviews) > 500:
        raise HTTPException(
            status_code=400, detail="Maximum 500 rows allowed per batch upload."
        )

    preds = predict_texts(reviews)

    results = []
    positive_count = 0
    negative_count = 0

    for review_text, pred in zip(reviews, preds):
        sentiment = pred["sentiment"]
        confidence = pred["confidence"]
        if sentiment == "positive":
            positive_count += 1
        else:
            negative_count += 1

        results.append(
            {
                "review": review_text,
                "sentiment": sentiment,
                "confidence": confidence,
            }
        )
        save_prediction(text=review_text, sentiment=sentiment, confidence=confidence)

    return {
        "results": results,
        "summary": {
            "positive": positive_count,
            "negative": negative_count,
        },
    }


# 4. Prediction History
@app.get("/api/history")
def get_history(limit: int = Query(default=20, ge=1, le=200)):
    return get_recent_predictions(limit=limit)


# 5. Model Information
@app.get("/api/model-info")
def get_model_info():
    return MODEL_METADATA


# Serve static files (CSS/JS) and HTML pages (we will build these next)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _serve_page(filename: str):
    file_path = STATIC_DIR / filename
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Page '{filename}' not created yet. API docs are live at /docs.",
        )
    return FileResponse(file_path)


@app.get("/")
def analyze_page():
    return _serve_page("index.html")


@app.get("/batch")
def batch_page():
    return _serve_page("batch.html")


@app.get("/history")
def history_page():
    return _serve_page("history.html")


@app.get("/about")
def about_page():
    return _serve_page("about.html")