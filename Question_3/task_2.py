import pandas as pd
from typing import List
from pathlib import Path
SCRIPT_DIR = Path(__file__).parent
trade_data_file = SCRIPT_DIR / "trade_data.csv"
output_file = SCRIPT_DIR / "task2_results.csv"

# Load Dataset

df = pd.read_csv(trade_data_file)

TAUS = [5, 10, 15, 20, 25, 30]

# Function 1

def expected_pnl(client: str, tau: List[int]) -> dict:
   
    client = df[df["Name"] == client].copy()

    per_horizon = []

    pnl_cols = []

    for t in tau:

        pnl = (client["Side"]*client["Volume"]*(client[f"M{t}"]-client["Trade Price"])
        )

        per_horizon.append(float(pnl.mean()))       

        pnl_cols.append(pnl)

    aggregate_trade_pnl = sum(pnl_cols) / len(pnl_cols)

    aggregate_expected_pnl = float(aggregate_trade_pnl.mean())

    return {
        "per_horizon": per_horizon,
        "aggregate": aggregate_expected_pnl
    }

# Function 2

def classify_client(client: str) -> str:

    agg_pnl = expected_pnl(client, TAUS)["aggregate"]

    if agg_pnl >= 0:
        return "profitable"

    return "costly"

# Function 3

def min_half_spread(client: str) -> float:

    client_df = df[df["Name"] == client]

    side = client_df["Side"]

    volume = client_df["Volume"]

    mean_mid = client_df[
        ["M5","M10","M15","M20","M25","M30"]
    ].mean(axis=1)

    A = (side* volume* (mean_mid - client_df["M0"])).mean()

    B = volume.mean()

    return max(0.0, -A / B)

# Submission CSV

def generate_task2_results():

    rows = []

    clients = sorted(
        df["Name"].unique()
    )

    for client in clients:

        result = expected_pnl(client,TAUS)

        per_horizon = result["per_horizon"]

        agg_pnl = result["aggregate"]

        delta_star = min_half_spread(client)

        rows.append({
            "client": f"Client{client}",
            "τ=5": per_horizon[0],
            "τ=10": per_horizon[1],
            "τ=15": per_horizon[2],
            "τ=20": per_horizon[3],
            "τ=25": per_horizon[4],
            "τ=30": per_horizon[5],
            "agg_pnl": agg_pnl,
            "delta*": delta_star
        })

    result_df = pd.DataFrame(rows)

    result_df.to_csv(
        output_file,
        index=False
    )

    print(result_df)

# Main

if __name__ == "__main__":

    generate_task2_results()