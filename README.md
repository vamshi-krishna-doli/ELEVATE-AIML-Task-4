# Movie Review Sentiment Analysis API & Web App (Task 4)

A deployed FastAPI REST API and web interface for predicting movie review sentiment, running batch CSV predictions, viewing recent SQLite history, and inspecting model metadata.

## Live Links
- **Live Application:** https://elevate-aiml-task-4.onrender.com
- **API Docs (Swagger UI):** https://elevate-aiml-task-4.onrender.com/docs

## Model Choice
This deployment uses the **Task 2 TF-IDF + Scikit-learn classifier** (`TF-IDF + Best Scikit-learn Classifier (Task 2)`) rather than a heavier transformer model such as DistilBERT so the service stays fast, reliable, and within free-tier memory limits on Render.

## Endpoints & Pages
- `/` — Analyze single review (`POST /api/predict`)
- `/batch` — Batch CSV prediction with summary pie chart & download (`POST /api/predict/batch`)
- `/history` — Recent prediction history (`GET /api/history`)
- `/about` — Model details & metrics (`GET /api/model-info`)
- `/api/health` — Health check & model load status

## Screenshots
![Analyze Page]("C:\Users\doliv\OneDrive\Documents\Desktop\output proof\Screenshot 2026-12-29 210540.png"
"C:\Users\doliv\OneDrive\Documents\Desktop\output proof\Screenshot 2026-12-29 210608.png"
"C:\Users\doliv\OneDrive\Documents\Desktop\output proof\Screenshot 2026-12-29 210627.png")
