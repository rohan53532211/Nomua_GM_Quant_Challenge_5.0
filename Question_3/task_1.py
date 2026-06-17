import pandas as pd
from typing import List

df = pd.read_csv("trade_data.csv")  #Loading dataset

# Adversity Profile Function

def adversity_profile(client: str,tau: List[int]) -> List[float]:

    client = df[df["Name"] == client]

    results = []

    for t in tau:

        pnl = (
            client["Side"]* client["Volume"]* (client[f"M{t}"] - client["Trade Price"])
        )

        adversity_percentage = (pnl < 0).mean() * 100

        results.append(round(adversity_percentage, 4))

    return results


# Generate Submission CSV

def generate_task1_results():
    taus = [5, 10, 15, 20, 25, 30]

    clients = sorted(df["Name"].unique())

    rows = []

    for client in clients:

        profile = adversity_profile(client, taus)

        rows.append({
            "client": f"CLient{client}",
            "τ=5": profile[0],
            "τ=10": profile[1],
            "τ=15": profile[2],
            "τ=20": profile[3],
            "τ=25": profile[4],
            "τ=30": profile[5]
        })

    result_df = pd.DataFrame(rows)

    result_df.to_csv(
        "task1_results.csv",
        index=False
    )

    print(result_df)


if __name__ == "__main__":

    generate_task1_results()