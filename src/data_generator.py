from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_fraud_network_data(
    n_normal_accounts: int = 1200,
    n_normal_tx: int = 18000,
    n_fraud_rings: int = 12,
    accounts_per_ring: int = 8,
    tx_per_fraud_account: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera dataset transacional sintético com anéis de fraude estruturados em rede."""
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2026-01-01 00:00:00")
    total_seconds = 90 * 24 * 3600  # Janela de 90 dias

    merchants = [f"MERCH_{i:03d}" for i in range(1, 81)]
    categories = ["ecommerce", "electronics", "travel", "food", "gaming", "services"]

    records: list[dict] = []

    # 1. Perfis normais: cada conta tem 1-2 cartões, 1-2 devices e 1-3 IPs próprios
    normal_accounts = [f"ACC_{i:05d}" for i in range(1, n_normal_accounts + 1)]
    account_assets: dict[str, dict[str, list[str]]] = {}

    for idx, acc in enumerate(normal_accounts, start=1):
        account_assets[acc] = {
            "cards": [f"CARD_{idx:05d}_{k}" for k in range(rng.integers(1, 3))],
            "devices": [f"DEV_{idx:05d}_{k}" for k in range(rng.integers(1, 3))],
            "ips": [f"IP_{idx:05d}_{k}" for k in range(rng.integers(1, 4))],
        }

    # Gera transações legítimas (com ~0.5% de fraude isolada/oportunista para realismo)
    chosen_accs = rng.choice(normal_accounts, size=n_normal_tx)
    offsets = rng.integers(0, total_seconds, size=n_normal_tx)
    amounts = np.round(rng.lognormal(mean=4.6, sigma=0.8, size=n_normal_tx), 2)

    for i in range(n_normal_tx):
        acc = chosen_accs[i]
        assets = account_assets[acc]
        is_isolated_fraud = int(rng.random() < 0.005)
        amount = float(amounts[i] * (2.5 if is_isolated_fraud else 1.0))

        records.append(
            {
                "tx_id": f"TX_N_{i:06d}",
                "timestamp": start_date + pd.Timedelta(seconds=int(offsets[i])),
                "account_id": acc,
                "card_id": str(rng.choice(assets["cards"])),
                "device_id": str(rng.choice(assets["devices"])),
                "ip_address": str(rng.choice(assets["ips"])),
                "merchant_id": str(rng.choice(merchants)),
                "category": str(rng.choice(categories)),
                "amount": round(amount, 2),
                "is_fraud": is_isolated_fraud,
                "ring_id": "NONE",
            }
        )

    # 2. Anéis de fraude: múltiplas contas compartilham pool restrito de cartões/devices/IPs
    tx_counter = 0
    for ring_idx in range(1, n_fraud_rings + 1):
        ring_id = f"RING_{ring_idx:02d}"
        ring_accounts = [
            f"ACC_F_{ring_idx:02d}_{a:02d}" for a in range(1, accounts_per_ring + 1)
        ]

        # Recursos compartilhados pelo anel (criam alta densidade no grafo bipartido)
        shared_cards = [f"CARD_F_{ring_idx:02d}_{c}" for c in range(1, 4)]
        shared_devices = [f"DEV_F_{ring_idx:02d}_{d}" for d in range(1, 3)]
        shared_ips = [f"IP_F_{ring_idx:02d}_{p}" for p in range(1, 4)]

        # Cada anel atua durante toda a janela (treino + teste) para testar detecção temporal
        ring_start = int(rng.integers(0, total_seconds // 3))
        ring_span = total_seconds - ring_start

        for acc in ring_accounts:
            for _ in range(tx_per_fraud_account):
                offset = ring_start + int(rng.integers(0, ring_span))
                # Valores parecidos com transações normais para dificultar modelos puramente tabulares
                amount = float(np.round(rng.lognormal(mean=5.1, sigma=0.7), 2))
                is_fraud = int(rng.random() < 0.85)  # 15% de ruído legítimo para camuflagem

                records.append(
                    {
                        "tx_id": f"TX_F_{tx_counter:06d}",
                        "timestamp": start_date + pd.Timedelta(seconds=offset),
                        "account_id": acc,
                        "card_id": str(rng.choice(shared_cards)),
                        "device_id": str(rng.choice(shared_devices)),
                        "ip_address": str(rng.choice(shared_ips)),
                        "merchant_id": str(rng.choice(merchants[:25])),
                        "category": str(rng.choice(["electronics", "ecommerce", "gaming"])),
                        "amount": round(amount, 2),
                        "is_fraud": is_fraud,
                        "ring_id": ring_id,
                    }
                )
                tx_counter += 1

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "raw" / "transactions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_fraud_network_data()
    df.to_csv(output_path, index=False)

    fraud_rate = df["is_fraud"].mean() * 100
    print(f"Dataset salvo em: {output_path}")
    print(f"Total de transações: {len(df):,}")
    print(f"Taxa de fraude: {fraud_rate:.2f}% ({df['is_fraud'].sum():,} fraudes)")
    print(f"Contas únicas: {df['account_id'].nunique():,}")

if __name__ == "__main__":
    main()