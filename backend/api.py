from __future__ import annotations
import os, json
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import agents
from bootstrap import initialise
from train_models import train
from runtime_overrides import install_overrides

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "transactions.csv"
ARTIFACTS = BASE / "artifacts"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Train the supplied demo models only if their artefacts are absent.
    if not (ARTIFACTS / "fraud_rf.joblib").exists() or not (ARTIFACTS / "aml_isolation_forest.joblib").exists():
        train(str(DATA), str(ARTIFACTS))
    install_overrides()
    initialise(data_path=str(DATA), artifact_dir=str(ARTIFACTS), load_llm=False)
    yield

app = FastAPI(title="DisputeIQ API", version="1.0.0", lifespan=lifespan)
origins = os.getenv("CORS_ORIGINS", "https://chethan21-dev.github.io,http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

class AnalyseRequest(BaseModel):
    complaint: str = Field(min_length=10, max_length=5000)
    account_hint: str = Field(default="", max_length=40)

@app.get("/health")
def health():
    return {"status": "ok", "dataset_rows": int(len(agents.DB)), "models": {"ml": agents.ML_MODEL is not None, "llm": agents.LLM_PIPELINE is not None, "anomaly": agents.ANOMALY_MODEL is not None}}

@app.get("/samples")
def samples():
    return {"samples": [
        {"name": "Duplicate ATM withdrawal", "complaint": "I was charged twice for withdrawing £200 at the ATM on 14/10/2026. Account ACC1001."},
        {"name": "ATM debit without cash", "complaint": "The ATM debited £300 but did not dispense cash on 18/10/2026. Account ACC1006."},
        {"name": "Returned unpaid cheque", "complaint": "I need help investigating a returned unpaid cheque for £1500 on 15/10/2026. Account ACC1002."},
        {"name": "Transaction information enquiry", "complaint": "I need information about a £216.00 payment on 21/08/2026. Account ACC1042."},
    ]}

@app.get("/dashboard")
def dashboard():
    if agents.DB.empty:
        raise HTTPException(503, "Transaction data is not loaded")
    df = agents.DB
    return {
        "total_transactions": int(len(df)),
        "accounts": int(df.account.nunique()),
        "exceptional_statuses": int((~df.status.isin(["OK", "RETURNED_UNPAID"])).sum()),
        "channels": df.channel.value_counts().to_dict(),
        "transaction_types": df.type.value_counts().to_dict(),
        "model_status": {"ml": agents.ML_MODEL is not None, "llm": agents.LLM_PIPELINE is not None, "aml": agents.ANOMALY_MODEL is not None},
        "data_notice": "Synthetic demonstration ledger; not live banking data."
    }

@app.post("/analyse")
def analyse(req: AnalyseRequest):
    try:
        result = agents.run_pipeline(req.complaint, req.account_hint)
        # Make safety metadata explicit for the UI.
        result["human_approval_required"] = True
        result["automated_actions_performed"] = []
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {type(exc).__name__}: {exc}")

@app.get("/metrics")
def metrics():
    path = ARTIFACTS / "training_metrics.json"
    if not path.exists(): return {"available": False}
    return {"available": True, **json.loads(path.read_text())}
