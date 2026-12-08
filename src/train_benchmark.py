from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


UNSUPERVISED_GRAPH_FEATURES = [
    "graph_degree",
    "graph_avg_entity_degree",
    "graph_max_entity_degree",
    "graph_pagerank",
    "graph_betweenness",
    "graph_community_size",
    "graph_component_size",
]

FULL_GRAPH_FEATURES = UNSUPERVISED_GRAPH_FEATURES + ["graph_component_fraud_rate"]


def build_category_maps(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    cat_map = {val: idx for idx, val in enumerate(sorted(train_df["category"].unique()))}
    merch_map = {val: idx for idx, val in enumerate(sorted(train_df["merchant_id"].unique()))}
    return cat_map, merch_map


def prepare_tabular_features(
    df: pd.DataFrame,
    cat_map: dict[str, int],
    merch_map: dict[str, int],
) -> pd.DataFrame:
    """Cria features temporais e codifica categorias usando mapas do treino."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["log_amount"] = np.log1p(out["amount"])
    out["category_code"] = out["category"].map(cat_map).fillna(-1).astype(int)
    out["merchant_code"] = out["merchant_id"].map(merch_map).fillna(-1).astype(int)
    return out


def recall_at_top_k(y_true: np.ndarray, y_scores: np.ndarray, k_frac: float = 0.05) -> float:
    n_top = max(1, int(len(y_true) * k_frac))
    top_idx = np.argsort(y_scores)[::-1][:n_top]
    total_positives = y_true.sum()
    return float(y_true[top_idx].sum() / total_positives) if total_positives > 0 else 0.0


def optimize_roi_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    amounts: np.ndarray,
    review_cost: float = 15.0,
) -> dict[str, float]:
    """Encontra o threshold que maximiza a economia líquida (fraude evitada - custo de revisão)."""
    best_net_savings = -np.inf
    best_thresh = 0.50
    best_prevented = 0.0
    best_review_cost = 0.0

    for thresh in np.linspace(0.05, 0.95, 91):
        flagged = y_proba >= thresh
        prevented_loss = float(amounts[(flagged) & (y_true == 1)].sum())
        total_review_cost = float(flagged.sum() * review_cost)
        net_savings = prevented_loss - total_review_cost

        if net_savings > best_net_savings:
            best_net_savings = net_savings
            best_thresh = float(thresh)
            best_prevented = prevented_loss
            best_review_cost = total_review_cost

    total_fraud_volume = float(amounts[y_true == 1].sum())
    return {
        "optimal_threshold": round(best_thresh, 2),
        "fraud_prevented_brl": round(best_prevented, 2),
        "review_cost_brl": round(best_review_cost, 2),
        "net_savings_brl": round(best_net_savings, 2),
        "fraud_volume_captured_pct": round(
            (best_prevented / total_fraud_volume * 100) if total_fraud_volume > 0 else 0.0, 2
        ),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    amounts: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    roi = optimize_roi_threshold(y_true, y_proba, amounts)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall_at_5pct": round(recall_at_top_k(y_true, y_proba, k_frac=0.05), 4),
        **roi,
    }


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
) -> tuple[lgb.LGBMClassifier, dict[str, float | str], np.ndarray]:
    X_train = train_df[feature_cols]
    y_train = train_df["is_fraud"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["is_fraud"].to_numpy()
    amounts = test_df["amount"].to_numpy()

    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics: dict[str, float | str] = {"model": model_name}
    metrics.update(evaluate_predictions(y_test, y_proba, amounts))
    return model, metrics, y_proba


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(processed_dir / "train_features.csv")
    test_raw = pd.read_csv(processed_dir / "test_features.csv")

    cat_map, merch_map = build_category_maps(train_raw)
    train_df = prepare_tabular_features(train_raw, cat_map, merch_map)
    test_df = prepare_tabular_features(test_raw, cat_map, merch_map)

    tabular_cols = [
        "amount",
        "log_amount",
        "hour",
        "dayofweek",
        "is_weekend",
        "category_code",
        "merchant_code",
    ]
    unsupervised_sna_cols = tabular_cols + UNSUPERVISED_GRAPH_FEATURES
    full_sna_cols = tabular_cols + FULL_GRAPH_FEATURES

    # 1. Baseline Tabular
    _, base_metrics, _ = train_and_evaluate(
        train_df, test_df, tabular_cols, model_name="LightGBM_Tabular_Baseline"
    )

    # 2. Ablação Cold-Start (SNA sem histórico de fraude)
    _, unsup_metrics, _ = train_and_evaluate(
        train_df, test_df, unsupervised_sna_cols, model_name="LightGBM_Tabular_plus_Unsupervised_SNA"
    )

    # 3. Modelo Completo (Tabular + SNA Completo)
    sna_model, sna_metrics, sna_proba = train_and_evaluate(
        train_df, test_df, full_sna_cols, model_name="LightGBM_Tabular_plus_Full_SNA"
    )

    results_df = pd.DataFrame([base_metrics, unsup_metrics, sna_metrics])
    results_df.to_csv(processed_dir / "benchmark_results.csv", index=False)

    # Importância por Gain
    importance_df = pd.DataFrame(
        {
            "feature": full_sna_cols,
            "importance_gain": sna_model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("importance_gain", ascending=False)
    importance_df.to_csv(processed_dir / "feature_importance.csv", index=False)

    # Explicabilidade SHAP (Global no conjunto de teste)
    explainer = shap.TreeExplainer(sna_model)
    raw_shap = explainer.shap_values(test_df[full_sna_cols])
    shap_vals = raw_shap[1] if isinstance(raw_shap, list) else raw_shap

    shap_summary_df = pd.DataFrame(
        {
            "feature": full_sna_cols,
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_summary_df.to_csv(processed_dir / "shap_summary.csv", index=False)

    # Salva predições + top 3 fatores SHAP por transação (para alertas explicáveis)
    top_reasons: list[str] = []
    for row_shap in shap_vals:
        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        reasons = [f"{full_sna_cols[i]} ({row_shap[i]:+.2f})" for i in top_idx]
        top_reasons.append(" | ".join(reasons))

    test_scored = test_df[["tx_id", "timestamp", "account_id", "amount", "is_fraud", "ring_id"]].copy()
    test_scored["fraud_score"] = np.round(sna_proba, 4)
    test_scored["top_shap_reasons"] = top_reasons
    test_scored.to_csv(processed_dir / "test_predictions.csv", index=False)

    # Exporta bundle para inferência na API FastAPI
    bundle = {
        "model": sna_model,
        "feature_cols": full_sna_cols,
        "cat_map": cat_map,
        "merch_map": merch_map,
        "optimal_threshold": sna_metrics["optimal_threshold"],
    }
    joblib.dump(bundle, models_dir / "lgbm_sna_bundle.joblib")

    print("\n=== BENCHMARK COMPLETO (ABLAÇÃO + ROI FINANCEIRO) ===")
    print(results_df.to_string(index=False))
    print("\n=== TOP 8 FEATURES (MEAN |SHAP|) ===")
    print(shap_summary_df.head(8).to_string(index=False))
    print(f"\nBundle salvo em: {models_dir / 'lgbm_sna_bundle.joblib'}")


if __name__ == "__main__":
    main()