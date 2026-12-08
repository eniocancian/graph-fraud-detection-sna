# 🕸️ Graph Fraud Detection (SNA + LightGBM + FastAPI)

[![CI - Graph Fraud Detection](https://github.com/eniocancian/graph-fraud-detection-sna/actions/workflows/ci.yml/badge.svg)](https://github.com/eniocancian/graph-fraud-detection-sna/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/ML-LightGBM-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Pipeline ponta a ponta de **Análise de Redes Sociais (SNA)** aplicada à detecção de anéis de fraude financeira. O projeto constrói um grafo bipartido (**Contas ↔ Cartões, Dispositivos e IPs**) estritamente sobre o conjunto de treino temporal (zero *data leakage*), extrai métricas topológicas de rede, realiza estudo de ablação *Cold-Start*, otimiza o *threshold* por **ROI financeiro**, entrega explicabilidade via **SHAP** e expõe o modelo em tempo real via **FastAPI** e **Streamlit**.

---

## 🎯 Problema de Negócio & Motivação

Fraudes financeiras organizadas raramente ocorrem de forma isolada: fraudadores reutilizam infraestrutura (dispositivos, cartões e endereços IP) entre múltiplas contas "laranjas" para pulverizar transações e escapar de regras tabulares tradicionais.

Modelos puramente tabulares analisam cada transação de forma independente, perdendo o sinal relacional. Este projeto demonstra quantitativamente como a **engenharia de features baseada em grafos (SNA)** captura anéis de fraude, reduz falsos positivos e maximiza o retorno financeiro líquido da operação de risco.

---

## 🔬 Metodologia & Arquitetura Analítica

1. **🎲 Simulação Transacional Realista (`src/data_generator.py`):** Geração de transações legítimas e anéis de fraude coordenados com compartilhamento de cartões, dispositivos e IPs.
2. **⏳ Split Temporal Anti-Leakage (`src/graph_features.py`):** Divisão cronológica **70/30** (**13.406** transações de treino / **5.746** de teste). O grafo e todas as métricas de rede são calculados **exclusivamente no conjunto de treino**.
3. **🕸️ Modelagem em Grafo Bipartido (`src/graph_builder.py`):** Construção de rede heterogênea (`Account ↔ Card / Device / IP`) com **7.317 nós** (**1.296 contas** e **6.021 entidades**), **6.664 arestas** e **1.212 componentes conectados**.
4. **📐 Engenharia de Features Topológicas (SNA):**
   * **Centralidade & Influência:** Grau da conta, grau médio/máximo das entidades compartilhadas, *PageRank* e *Betweenness Centrality*.
   * **Detecção de Comunidades:** Algoritmo de **Louvain** e tamanho do componente conectado.
   * **Risco Histórico do Componente:** Taxa histórica de fraude no componente (isolada no estudo de ablação).
5. **🧪 Estudo de Ablação & ROI Financeiro (`src/train_benchmark.py`):** Comparação entre 3 arquiteturas **LightGBM** com otimização de *threshold* baseada em custo real (`perda de 100% do valor em fraudes não detectadas` vs. `R$ 15,00 por revisão manual`).
6. **🔍 Explicabilidade & Produção (`SHAP`, `FastAPI`, `Streamlit`):** Motivos individuais por alerta (*reason codes*), endpoint de inferência em tempo real (`/predict`) e explorador visual de anéis com **PyVis**.

---

## 📊 Resultados do Benchmark (Split Temporal 70/30)

| Modelo | PR-AUC | ROC-AUC | F1-Score | Recall@5% | Threshold Ótimo | Custo Revisão (R$) | Economia Líquida (R$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM Tabular (Baseline)** | 0.3591 | 0.9116 | 0.4375 | 30.75% | 0.28 | R$ 16.170,00 | R$ 53.690,33 |
| **LightGBM + Unsupervised SNA (*Cold-Start*)** | **0.8273** | **0.9743** | **0.8755** | **68.42%** | **0.15** | R$ 7.365,00 | **R$ 61.771,16** |
| **LightGBM + Full SNA** | 0.8158 | 0.9654 | 0.8466 | 68.14% | 0.64 | **R$ 6.240,00** | R$ 60.867,88 |

### 💡 Principais Achados
* 🚀 **+130,4% em PR-AUC:** As features de grafo elevaram a PR-AUC de `0.3591` para `0.8273` e mais que dobraram a captura de fraudes no Top 5% de alertas (`30.75%` → `68.42%`).
* 🛡️ **Robustez em *Cold-Start* (Zero-Day Rings):** O modelo **Unsupervised SNA** (usando apenas topologia pura, sem taxa histórica de fraude) superou o modelo completo em PR-AUC, F1-Score e ROI — provando capacidade de detectar novos anéis sem histórico prévio.
* 💰 **Impacto Financeiro Direto:** Redução de **54,5%** no custo de revisão manual (`R$ 16.170,00` → `R$ 7.365,00`) e **+R$ 8.080,83** em economia líquida adicional no conjunto de teste.

---

## 🔍 Explicabilidade Global & Local (SHAP)

O pipeline gera tanto o ranking global (**Mean |SHAP|**) quanto os **Top 3 fatores explicativos** para cada alerta exibido no dashboard:

1. `graph_component_fraud_rate` (`2.1240`) — taxa histórica de fraude no componente conectado (calculada sem vazamento)
2. `graph_avg_entity_degree` (`0.2931`) — grau médio de compartilhamento de cartões, dispositivos e IPs
3. `amount` (`0.1177`) — valor da transação
4. `merchant_code` (`0.0680`) — estabelecimento comercial
5. `hour` (`0.0528`) — horário da transação
6. `graph_pagerank` (`0.0324`) — influência estrutural da conta na rede

---

## 📁 Estrutura do Repositório

```text
graph-fraud-detection-sna/
├── .github/workflows/ci.yml   # ⚙️ CI automático com pytest no GitHub Actions
├── data/
│   ├── raw/                   # 📄 Transações geradas sinteticamente
│   └── processed/             # 📊 Features de grafo, benchmark, SHAP e predições
├── models/                    # 📦 Bundle LightGBM serializado (joblib)
├── src/
│   ├── data_generator.py      # 🎲 Simulação de transações normais e anéis de fraude
│   ├── graph_builder.py       # 🕸️ Construção do grafo bipartido (NetworkX)
│   ├── graph_features.py      # 📐 Extração de métricas de SNA sem data leakage
│   ├── train_benchmark.py     # 🧪 Ablação (3 modelos), ROI financeiro, SHAP e export
│   └── api.py                 # ⚡ Endpoint FastAPI (/health e /predict)
├── app/
│   └── dashboard.py           # 🖥️ Dashboard interativo (Streamlit + PyVis + Plotly)
├── tests/
│   └── test_graph_pipeline.py # ✅ Testes unitários de integridade e anti-leakage
├── requirements.txt
└── LICENSE
```

---

## 🚀 Como Executar Localmente

```bash
# 1. Clonar o repositório
git clone [https://github.com/eniocancian/graph-fraud-detection-sna.git](https://github.com/eniocancian/graph-fraud-detection-sna.git)
cd graph-fraud-detection-sna

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Gerar dataset transacional com anéis de fraude
python src/data_generator.py

# 4. Construir grafo bipartido e extrair features de SNA (split temporal)
python -m src.graph_features

# 5. Rodar benchmark (Ablação + ROI + SHAP + Export do modelo)
python -m src.train_benchmark

# 6. Validar testes unitários
pytest

# 7. Subir API de inferência em tempo real (Swagger em [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
uvicorn src.api:app --reload

# 8. Abrir dashboard interativo
streamlit run app/dashboard.py
```

---

## ⚡ Exemplo de Inferência em Tempo Real (`POST /predict`)

**Request:**
```json
{
  "account_id": "ACC_F_01_01",
  "amount": 450.0,
  "merchant_id": "MERCH_005",
  "category": "electronics",
  "timestamp": "2026-12-08T19:43:49.221Z"
}
```

**Response (`200 OK`):**
```json
{
  "account_id": "ACC_F_01_01",
  "fraud_score": 0.9921,
  "optimal_threshold": 0.64,
  "risk_tier": "HIGH",
  "recommended_action": "BLOCK_AND_REVIEW",
  "account_in_graph": true
}
```

---

## 🛠️ Stack Tecnológica

* 🕸️ **Grafos & SNA:** `NetworkX`, `python-louvain`, `PyVis`
* 🤖 **Machine Learning & XAI:** `LightGBM`, `scikit-learn`, `SHAP`
* ⚡ **Serving & Visualização:** `FastAPI`, `Uvicorn`, `Pydantic`, `Joblib`, `Streamlit`, `Plotly`
* ✅ **Engenharia & Qualidade:** `pytest`, `GitHub Actions`

---

## 👤 Autor

**Ênio Fernando Cancian Júnior**  
🔗 GitHub: [@eniocancian](https://github.com/eniocancian)