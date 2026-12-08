from __future__ import annotations

import pandas as pd

from src.data_generator import generate_fraud_network_data
from src.graph_builder import build_bipartite_transaction_graph, summarize_graph
from src.graph_features import (
    attach_graph_features,
    extract_account_graph_features,
    temporal_train_test_split,
)


def test_temporal_split_has_no_leakage() -> None:
    df = generate_fraud_network_data(
        n_normal_accounts=50,
        n_normal_tx=400,
        n_fraud_rings=2,
        accounts_per_ring=4,
        tx_per_fraud_account=6,
        seed=7,
    )
    train_df, test_df = temporal_train_test_split(df, train_ratio=0.70)

    assert len(train_df) + len(test_df) == len(df)
    assert train_df["timestamp"].max() <= test_df["timestamp"].min()


def test_bipartite_graph_structure_and_components() -> None:
    df = generate_fraud_network_data(
        n_normal_accounts=30,
        n_normal_tx=300,
        n_fraud_rings=3,
        accounts_per_ring=5,
        tx_per_fraud_account=5,
        seed=11,
    )
    G = build_bipartite_transaction_graph(df)
    stats = summarize_graph(G)

    assert stats["account_nodes"] == df["account_id"].nunique()
    assert stats["total_edges"] > 0
    # Nenhuma aresta deve ligar duas contas diretamente (grafo estritamente bipartido)
    for u, v in G.edges():
        assert G.nodes[u]["bipartite"] != G.nodes[v]["bipartite"]


def test_graph_features_attach_without_nulls() -> None:
    df = generate_fraud_network_data(
        n_normal_accounts=40,
        n_normal_tx=350,
        n_fraud_rings=2,
        accounts_per_ring=5,
        tx_per_fraud_account=6,
        seed=19,
    )
    train_df, test_df = temporal_train_test_split(df, train_ratio=0.70)
    G_train = build_bipartite_transaction_graph(train_df)
    acc_features = extract_account_graph_features(G_train, train_df, betweenness_k=50)

    enriched_test = attach_graph_features(test_df, acc_features)
    assert len(enriched_test) == len(test_df)
    assert enriched_test["graph_pagerank"].isna().sum() == 0
    assert (enriched_test["graph_component_fraud_rate"] >= 0.0).all()