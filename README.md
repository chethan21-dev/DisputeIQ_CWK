# DisputeIQ — Multi-Agent Banking Dispute Decision Support

DisputeIQ is an MSc Intelligent Systems demonstrator that coordinates seven specialist agents to analyse synthetic banking transaction disputes. It combines a React + TypeScript frontend with a FastAPI backend.

## Architecture

- **Frontend:** React, TypeScript, Vite, Recharts. Deployed on GitHub Pages.
- **Backend:** FastAPI and the existing seven-agent pipeline. Deployed on Render.
- **Data:** 2,177 synthetic transaction records across 60 synthetic accounts, loaded from `backend/data/transactions.csv`.
- **Case handling:** Temporary, in-memory browser session only. No SQL database, user accounts or permanent case history. Refreshing the page clears the current case.
- **LLM:** The hosted demo starts with the deterministic/rules fallback; it does not download Qwen or require a model token.

## Deploy

### 1. Deploy the API on Render

1. Create a new **Blueprint** in Render and connect this repository.
2. Render reads `render.yaml` and creates the `disputeiq-api` web service.
3. Wait for the first build and model initialisation to finish.
4. Check `https://disputeiq-api.onrender.com/health`. A healthy response includes the dataset row count and model availability.

The free Render service may sleep after inactivity; its first request after sleeping can take some time. Its filesystem is ephemeral, which is acceptable because the demo does not persist cases. Model artefacts are generated at startup if absent.

### 2. Enable GitHub Pages

1. In the repository, open **Settings → Pages**.
2. Under **Build and deployment**, choose **GitHub Actions** as the source.
3. Push to `main` (or run the `Deploy DisputeIQ frontend to GitHub Pages` workflow manually).
4. The frontend will be published at `https://chethan21-dev.github.io/DisputeIQ_CWK/`.

The Pages workflow builds the frontend with `VITE_API_URL=https://disputeiq-api.onrender.com`. The Vite base path is configured for this repository name.

## Run locally

### Backend (Python 3.11 recommended)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

### Frontend

```bash
cd frontend
npm install
# Create frontend/.env with VITE_API_URL=http://127.0.0.1:8000 for local development
npm run dev
```

Open `http://localhost:5173`. API docs are at `http://127.0.0.1:8000/docs`.

## API endpoints

- `GET /health` — backend and model health
- `GET /dashboard` — synthetic dataset summary
- `GET /samples` — example complaints
- `GET /metrics` — model training metrics (proxy-label evaluation)
- `POST /analyse` — run the seven-agent investigation pipeline

## Safety, evaluation and limitations

- All ledger data is synthetic. Never enter real customer or banking information.
- The system is decision support only. Human approval is required; it performs no refunds, account changes or other financial actions.
- Fraud model metrics are based on synthetic weak heuristic labels, not adjudicated fraud outcomes. Scores are proxy risk indicators, not real-world fraud probabilities.
- AML anomaly indicators are triage signals, not proof of money laundering.
- A matched transaction or low risk score cannot independently disprove a customer's complaint.
- The weekly activity chart is illustrative. Case review state is temporary and not a persistent audit record.

## Repository structure

```text
backend/                 FastAPI API and seven-agent Python backend
  agents.py              Specialist agents and orchestrator
  bootstrap.py           Dataset/model initialisation
  runtime_overrides.py   Validated intake and safe routing corrections
  data/transactions.csv  Synthetic demonstration ledger
  train_models.py        Reproducible weak-label model training
frontend/                React + TypeScript application
.github/workflows/       GitHub Pages deployment workflow
render.yaml              Render API deployment blueprint
```
