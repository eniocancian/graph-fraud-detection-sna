from __future__ import annotations

import networkx as nx
import pandas as pd


ENTITY_COLUMNS = ("card_id", "device_id", "ip_address")


def build_bipartite_transaction_graph(
    df: pd.DataFrame,
    entity_cols: tuple[str, ...] = ENTITY_COLUMNS,
) -> nx.Graph:
    """Constrói um grafo bipartido (Contas <-> Entidades) a partir de transações."""
    G = nx.Graph()

    # Adiciona nós de contas com atributo bipartite=0
    accounts = df["account_id"].unique()
    G.add_nodes_from(accounts, node_type="account", bipartite=0)

    # Adiciona nós de entidades (cartões, devices, IPs) com atributo bipartite=1
    for col in entity_cols:
        entities = df[col].dropna().unique()
        G.add_nodes_from(entities, node_type=col, bipartite=1)

        # Agrega arestas (account_id, entity) com contagem e soma de valor
        grouped = (
            df.groupby(["account_id", col], as_index=False)
            .agg(tx_count=("amount", "size"), total_amount=("amount", "sum"))
        )

        edges = [
            (
                row.account_id,
                getattr(row, col),
                {
                    "weight": int(row.tx_count),
                    "total_amount": float(row.total_amount),
                    "edge_type": f"uses_{col}",
                },
            )
            for row in grouped.itertuples(index=False)
        ]
        G.add_edges_from(edges)

    return G


def summarize_graph(G: nx.Graph) -> dict[str, int | float]:
    """Retorna estatísticas estruturais básicas do grafo."""
    account_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "account"]
    entity_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") != "account"]

    return {
        "total_nodes": G.number_of_nodes(),
        "account_nodes": len(account_nodes),
        "entity_nodes": len(entity_nodes),
        "total_edges": G.number_of_edges(),
        "connected_components": nx.number_connected_components(G),
        "density": round(nx.density(G), 6),
    }