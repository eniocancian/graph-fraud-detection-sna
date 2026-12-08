from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
from pyvis.network import Network
import streamlit as st
import streamlit.components.v1 as components

from src.graph_builder import build_bipartite_transaction_graph


st.set_page_config(
    page_title="Graph Fraud Detection (SNA + ML)",
    layout="wide",
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "transactions.csv")
    bench_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "benchmark_results.csv")
    shap_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "shap_summary.csv")
    preds_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_predictions.csv")
    return raw_df, bench_df, shap_df, preds_df


def render_ring_pyvis(df_ring: pd.DataFrame) -> str:
    """Gera HTML interativo do subgrafo bipartido de um anel de fraude."""
    G = build_bipartite_transaction_graph(df_ring)

    net = Network(height="540px", width="100%", bgcolor="#0e1117", font_color="white")
    net.barnes_hut(gravity=-4000, central_gravity=0.3, spring_length=110)

    color_map = {
        "account": "#ff4b4b",
        "card_id": "#1f77b4",
        "device_id": "#ff9f1c",
        "ip_address": "#2ec4b6",
    }
    shape_map = {
        "account": "dot",
        "card_id": "square",
        "device_id": "triangle",
        "ip_address": "diamond",
    }

    for node, data in G.nodes(data=True):
        ntype = data.get("node_type", "account")
        deg = G.degree(node)
        net.add_node(
            node,
            label=node,
            title=f"{node} ({ntype}) | Grau: {deg}",
            color=color_map.get(ntype, "#cccccc"),
            shape=shape_map.get(ntype, "dot"),
            size=16 + min(deg * 2, 24),
        )

    for u, v, data in G.edges(data=True):
        net.add_edge(
            u,
            v,
            value=data.get("weight", 1),
            title=f"Transações: {data.get('weight', 1)} | Total: R$ {data.get('total_amount', 0):.2f}",
            color="#666666",
        )

    return net.generate_html()


def main() -> None:
    st.title("Detecção de Anéis de Fraude com SNA + LightGBM")
    st.caption("Ablação Cold-Start, otimização de threshold por ROI financeiro e explicabilidade SHAP.")

    raw_df, bench_df, shap_df, preds_df = load_data()

    base = bench_df.loc[bench_df["model"] == "LightGBM_Tabular_Baseline"].iloc[0]
    best = bench_df.loc[bench_df["model"] == "LightGBM_Tabular_plus_Unsupervised_SNA"].iloc[0]

    # KPIs principais (Melhor modelo SNA vs Baseline)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PR-AUC (Cold-Start SNA)", f"{best['pr_auc']:.4f}", f"+{best['pr_auc'] - base['pr_auc']:.4f} vs Baseline")
    c2.metric("F1-Score (SNA)", f"{best['f1_score']:.4f}", f"+{best['f1_score'] - base['f1_score']:.4f} vs Baseline")
    c3.metric(
        "Recall@Top-5%",
        f"{best['recall_at_5pct'] * 100:.1f}%",
        f"+{(best['recall_at_5pct'] - base['recall_at_5pct']) * 100:.1f} p.p.",
    )
    c4.metric(
        "Economia Líquida (ROI)",
        f"R$ {best['net_savings_brl']:,.2f}",
        f"+R$ {best['net_savings_brl'] - base['net_savings_brl']:,.2f} vs Baseline",
    )

    st.divider()

    # Gráficos lado a lado: Ablação ML + ROI Financeiro
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Estudo de Ablação (Métricas de Classificação)")
        metric_cols = ["pr_auc", "roc_auc", "f1_score", "recall_at_5pct"]
        melted = bench_df.melt(id_vars="model", value_vars=metric_cols, var_name="metric", value_name="score")
        fig_bench = px.bar(
            melted,
            x="metric",
            y="score",
            color="model",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#636efa", "#00cc96", "#ab63fa"],
        )
        fig_bench.update_layout(yaxis_range=[0, 1.08], legend_title_text="Modelo")
        st.plotly_chart(fig_bench, width="stretch")

    with col_right:
        st.subheader("Impacto Financeiro (Economia Líquida vs. Custo de Revisão)")
        roi_melted = bench_df.melt(
            id_vars="model",
            value_vars=["net_savings_brl", "review_cost_brl"],
            var_name="kpi",
            value_name="brl",
        )
        fig_roi = px.bar(
            roi_melted,
            x="model",
            y="brl",
            color="kpi",
            barmode="group",
            text_auto=",.0f",
            color_discrete_sequence=["#00cc96", "#ef553b"],
        )
        fig_roi.update_layout(yaxis_title="Valor (R$)", xaxis_title="", legend_title_text="Indicador")
        st.plotly_chart(fig_roi, width="stretch")

    st.divider()

    # Explicabilidade SHAP + Explorador de Anéis
    col_shap, col_ring = st.columns([1, 2])

    with col_shap:
        st.subheader("Explicabilidade Global (Mean |SHAP|)")
        top_shap = shap_df.head(10).sort_values("mean_abs_shap", ascending=True)
        fig_shap = px.bar(
            top_shap,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#ff4b4b"],
        )
        fig_shap.update_layout(xaxis_title="Impacto Médio |SHAP|", yaxis_title="")
        st.plotly_chart(fig_shap, width="stretch")

    with col_ring:
        st.subheader("Explorador Interativo de Anéis de Fraude (Grafo Bipartido)")
        rings = sorted([r for r in raw_df["ring_id"].unique() if r != "NONE"])
        selected_ring = st.selectbox("Selecione um anel de fraude para inspecionar:", rings)

        df_ring = raw_df[raw_df["ring_id"] == selected_ring]
        st.markdown(
            f"**{selected_ring}:** {df_ring['account_id'].nunique()} contas | "
            f"{len(df_ring)} transações | "
            f"Taxa de fraude real: **{df_ring['is_fraud'].mean() * 100:.1f}%**  \n"
            "Legenda: 🔴 Conta | 🟦 Cartão | 🟧 Dispositivo | 🟢 IP"
        )
        html_graph = render_ring_pyvis(df_ring)
        components.html(html_graph, height=560, scrolling=True)

    st.divider()
    st.subheader("Alertas de Maior Risco com Motivos SHAP (Conjunto de Teste)")
    st.dataframe(
        preds_df.sort_values("fraud_score", ascending=False).head(15),
        width="stretch",
        hide_index=True,
    )


if __name__ == "__main__":
    main()