"""Load DisputeIQ data, trained ML models and (optionally) the Qwen LLM."""
from __future__ import annotations
import argparse
import os
import joblib
import agents


def initialise(data_path="data/transactions.csv", artifact_dir="artifacts", load_llm=False):
    agents.load_data(data_path)

    fraud_path = os.path.join(artifact_dir, "fraud_rf.joblib")
    aml_path = os.path.join(artifact_dir, "aml_isolation_forest.joblib")
    fraud_model = fraud_features = aml_model = None

    if os.path.exists(fraud_path):
        bundle = joblib.load(fraud_path)
        fraud_model, fraud_features = bundle["model"], bundle["features"]
    if os.path.exists(aml_path):
        aml_model = joblib.load(aml_path)["model"]

    llm = None
    if load_llm:
        from transformers import pipeline
        import torch
        model_id = os.getenv("DISPUTEIQ_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        llm = pipeline(
            "text-generation",
            model=model_id,
            tokenizer=model_id,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

    agents.register_models(fraud_model, fraud_features, aml_model, llm)
    return {
        "dataset_rows": len(agents.DB),
        "ml_loaded": fraud_model is not None,
        "aml_loaded": aml_model is not None,
        "llm_loaded": llm is not None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--load-llm", action="store_true")
    args = parser.parse_args()
    print(initialise(args.data, args.artifacts, args.load_llm))
