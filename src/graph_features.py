from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd

from src.graph_builder import build_bipartite_transaction_graph, summarize_graph


def temporal_train_test_split(
    df: pd.DataFrame, train_ratio: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide transações cronologicamente para evitar vazamento temporal."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_ratio)
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()


def extract_account_graph_features(
    G: nx.Graph,
    train_df: pd.DataFrame,
    betweenness_k: int = 250,
    seed: int = 42,
) -> pd.DataFrame:
    """Calcula métricas de SNA para cada conta presente no grafo de treino."""
    account_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "account"]

    # 1. Centralidades globais
    pagerank = nx.pagerank(G, weight="weight")
    k_sample = min(betweenness_k, G.number_of_nodes())
    betweenness = nx.betweenness_centrality(G, k=k_sample, seed=seed)

    # 2. Detecção de comunidades (Louvain)
    partition = community_louvain.best_partition(G, weight="weight", random_state=seed)
    community_sizes = Counter(partition.values())

    # 3. Componentes conectados e taxa histórica de fraude no componente (apenas treino)
    acc_fraud_stats = (
        train_df.groupby("account_id")["is_fraud"]
        .agg(fraud_sum="sum", tx_total="size")
        .to_dict(orient="index")
    )

    node_to_comp_size: dict[str, int] = {}
    node_to_comp_fraud_rate: dict[str, float] = {}

    for comp in nx.connected_components(G):
        comp_accounts = [n for n in comp if G.nodes[n].get("node_type") == "account"]
        comp_size = len(comp_accounts)

        total_frauds = sum(acc_fraud_stats.get(a, {}).get("fraud_sum", 0) for a in comp_accounts)
        total_tx = sum(acc_fraud_stats.get(a, {}).get("tx_total", 0) for a in comp_accounts)
        comp_fraud_rate = total_frauds / total_tx if total_tx > 0 else 0.0

        for acc in comp_accounts:
            node_to_comp_size[acc] = comp_size
            node_to_comp_fraud_rate[acc] = comp_fraud_rate

    # 4. Montagem da tabela de features por conta
    rows: list[dict] = []
    for acc in account_nodes:
        neighbors = list(G.neighbors(acc))
        # Grau médio das entidades ligadas à conta (indica compartilhamento de cartões/IPs)
        shared_degrees = [G.degree(nb) for nb in neighbors]
        avg_entity_deg = float(np.mean(shared_degrees)) if shared_degrees else 0.0
        max_entity_deg = int(np.max(shared_degrees)) if shared_degrees else 0

        comm_id = partition.get(acc, -1)

        rows.append(
            {
                "account_id": acc,
                "graph_degree": G.degree(acc),
                "graph_avg_entity_degree": round(avg_entity_deg, 4),
                "graph_max_entity_degree": max_entity_deg,
                "graph_pagerank": pagerank.get(acc, 0.0),
                "graph_betweenness": betweenness.get(acc, 0.0),
                "graph_community_id": comm_id,
                "graph_community_size": community_sizes.get(comm_id, 1),
                "graph_component_size": node_to_comp_size.get(acc, 1),
                "graph_component_fraud_rate": round(node_to_comp_fraud_rate.get(acc, 0.0), 4),
            }
        )

    return pd.DataFrame(rows)


def attach_graph_features(
    df: pd.DataFrame, account_features: pd.DataFrame
) -> pd.DataFrame:
    """Faz left join das features de grafo na tabela de transações (preenchendo contas novas com 0)."""
    enriched = df.merge(account_features, on="account_id", how="left")
    graph_cols = [c for c in account_features.columns if c != "account_id"]
    enriched[graph_cols] = enriched[graph_cols].fillna(0)
    return enriched


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, parse_dates=["timestamp"])
    train_df, test_df = temporal_train_test_split(df, train_ratio=0.70)

    # Grafo construído ESTRITAMENTE com dados de treino
    G_train = build_bipartite_transaction_graph(train_df)
    stats = summarize_graph(G_train)
    print("Resumo do Grafo de Treino:", stats)

    acc_features = extract_account_graph_features(G_train, train_df)

    train_enriched = attach_graph_features(train_df, acc_features)
    test_enriched = attach_graph_features(test_df, acc_features)

    train_enriched.to_csv(processed_dir / "train_features.csv", index=False)
    test_enriched.to_csv(processed_dir / "test_features.csv", index=False)
    acc_features.to_csv(processed_dir / "account_graph_features.csv", index=False)

    print(f"Salvo: {processed_dir / 'train_features.csv'} ({len(train_enriched):,} linhas)")
    print(f"Salvo: {processed_dir / 'test_features.csv'} ({len(test_enriched):,} linhas)")


if __name__ == "__main__":
    main()