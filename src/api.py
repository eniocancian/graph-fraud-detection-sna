from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


app = FastAPI(
    title="Graph Fraud Detection API",
    description="Inferência em tempo real de risco de fraude usando LightGBM + SNA.",
    version="1.0.0",
)

BUNDLE_PATH = PROJECT_ROOT / "models" / "lgbm_sna_bundle.joblib"
GRAPH_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "account_graph_features.csv"

bundle = joblib.load(BUNDLE_PATH) if BUNDLE_PATH.exists() else None
account_graph_df = (
    pd.read_csv(GRAPH_FEATURES_PATH).set_index("account_id")
    if GRAPH_FEATURES_PATH.exists()
    else pd.DataFrame()
)


class TransactionRequest(BaseModel):
    account_id: str = Field(..., examples=["ACC_F_01_01"])
    amount: float = Field(..., gt=0, examples=[450.0])
    merchant_id: str = Field(..., examples=["MERCH_005"])
    category: str = Field(..., examples=["electronics"])
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class PredictionResponse(BaseModel):
    account_id: str
    fraud_score: float
    optimal_threshold: float
    risk_tier: str
    recommended_action: str
    account_in_graph: bool


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "graph_store_loaded": not account_graph_df.empty,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(tx: TransactionRequest) -> PredictionResponse:
    if bundle is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado. Rode src/train_benchmark.py primeiro.")

    in_graph = tx.account_id in account_graph_df.index
    graph_row = account_graph_df.loc[tx.account_id].to_dict() if in_graph else {}

    row = {
        "amount": tx.amount,
        "log_amount": float(np.log1p(tx.amount)),
        "hour": tx.timestamp.hour,
        "dayofweek": tx.timestamp.weekday(),
        "is_weekend": int(tx.timestamp.weekday() >= 5),
        "category_code": bundle["cat_map"].get(tx.category, -1),
        "merchant_code": bundle["merch_map"].get(tx.merchant_id, -1),
        "graph_degree": graph_row.get("graph_degree", 0),
        "graph_avg_entity_degree": graph_row.get("graph_avg_entity_degree", 0.0),
        "graph_max_entity_degree": graph_row.get("graph_max_entity_degree", 0),
        "graph_pagerank": graph_row.get("graph_pagerank", 0.0),
        "graph_betweenness": graph_row.get("graph_betweenness", 0.0),
        "graph_community_size": graph_row.get("graph_community_size", 0),
        "graph_component_size": graph_row.get("graph_component_size", 0),
        "graph_component_fraud_rate": graph_row.get("graph_component_fraud_rate", 0.0),
    }

    X = pd.DataFrame([row])[bundle["feature_cols"]]
    score = float(bundle["model"].predict_proba(X)[0, 1])
    thresh = float(bundle["optimal_threshold"])

    if score >= thresh:
        risk_tier, action = "HIGH", "BLOCK_AND_REVIEW"
    elif score >= thresh * 0.5:
        risk_tier, action = "MEDIUM", "STEP_UP_AUTH"
    else:
        risk_tier, action = "LOW", "APPROVE"

    return PredictionResponse(
        account_id=tx.account_id,
        fraud_score=round(score, 4),
        optimal_threshold=thresh,
        risk_tier=risk_tier,
        recommended_action=action,
        account_in_graph=in_graph,
    )