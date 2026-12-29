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
<img width="1883" height="867" alt="Screenshot 2026-12-29 210540" src="https://github.com/user-attachments/assets/1dbf6eb1-660f-47ed-8412-badc31058790" />
<img width="1862" height="767" alt="Screenshot 2026-12-29 210608" src="https://github.com/user-attachments/assets/591a32e5-7cb2-46df-8287-8bcfca39b174" />
<img width="1900" height="618" alt="Screenshot 2026-12-29 210627" src="https://github.com/user-attachments/assets/daf5ab5d-daff-40a7-b5b9-a18272557823" />
