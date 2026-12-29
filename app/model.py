from pathlib import Path
import joblib
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"

# Global variables so the model loads only once at startup
model = None
vectorizer = None

MODEL_METADATA = {
    "modelName": "TF-IDF + Best Scikit-learn Classifier (Task 2)",
    "version": "1.0.0",
    "accuracy": "Update with your Task 2 accuracy",
    "f1Score": "Update with your Task 2 F1 score",
    "trainedOn": "IMDb Movie Reviews Dataset",
}


def load_model():
    """Loads the saved model and vectorizer into memory once."""
    global model, vectorizer
    if model is None or vectorizer is None:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)


def is_model_loaded() -> bool:
    return model is not None and vectorizer is not None


def _format_label(raw_label) -> str:
    label_str = str(raw_label).strip().lower()
    if label_str in {"1", "pos", "positive"}:
        return "positive"
    return "negative"


def predict_texts(texts: list[str]) -> list[dict]:
    """Predicts sentiment and confidence for a list of review texts."""
    if not is_model_loaded():
        raise RuntimeError("Model is not loaded.")

    features = vectorizer.transform(texts)
    predictions = model.predict(features)

    # Use predict_proba if available; otherwise fall back to decision_function or 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)
        confidences = np.max(probs, axis=1).tolist()
    elif hasattr(model, "decision_function"):
        scores = np.abs(model.decision_function(features))
        # Map decision score smoothly into (0.5, 1.0)
        confidences = (1.0 / (1.0 + np.exp(-scores))).tolist()
    else:
        confidences = [1.0] * len(texts)

    results = []
    for raw_label, conf in zip(predictions, confidences):
        results.append(
            {
                "sentiment": _format_label(raw_label),
                "confidence": round(float(conf), 4),
            }
        )
    return results