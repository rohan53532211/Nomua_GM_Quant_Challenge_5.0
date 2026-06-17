
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# so we can import task_3 from the same folder
SCRIPT_DIR = Path(__file__).parent

sys.path.insert(0, str(SCRIPT_DIR))

import task_3 as task3

TAUS = [5, 10, 15, 20, 25, 30]
THETA_GRID = np.linspace(0.0, 1.0, 1001)


# ── helpers 

def _trade_pnl(df, tau):
    """LP PnL per trade at horizon τ."""
    return (df["Side"] * df["Volume"] * (df[f"M{tau}"] - df["Trade Price"])).values


def _get_probs(df, tau):
    """Get P(adverse) from Task 3 model for each trade."""
    model = task3.MODELS[tau]["model"]
    X = task3._feature_frame(df)
    return model.predict_proba(X)[:, 1]


def _sweep_theta(probs, pnl, theta_grid):

    if len(probs) == 0:
        return np.zeros(len(theta_grid))

    order = np.argsort(probs)
    probs_sorted = probs[order]
    pnl_sorted = pnl[order]
    cumsum = np.cumsum(pnl_sorted)

    # for each θ, find how many trades have p <= θ
    idx = np.searchsorted(probs_sorted, theta_grid, side="right") - 1

    curve = np.zeros(len(theta_grid))
    valid = idx >= 0
    curve[valid] = cumsum[idx[valid]]
    return curve


def optimal_threshold(tau, client=None):
    if not task3.MODELS:
        task3.train_all_models()

    val_df = task3.VAL_DF
    test_df = task3.TEST_DF

    # filter by client if needed
    if client is not None:
        val_df = val_df[val_df["Name"] == client]
        test_df = test_df[test_df["Name"] == client]

    # validation sweep
    val_probs = _get_probs(val_df, tau)
    val_pnl = _trade_pnl(val_df, tau)
    val_curve = _sweep_theta(val_probs, val_pnl, THETA_GRID)

    best_idx = int(np.argmax(val_curve))
    theta_star = float(THETA_GRID[best_idx])
    best_val_pnl = float(val_curve[best_idx])

    # evaluate on test set with the chosen θ*
    test_probs = _get_probs(test_df, tau)
    test_pnl = _trade_pnl(test_df, tau)
    final_test_pnl = float(test_pnl[test_probs <= theta_star].sum())

    return {
        "theta": round(theta_star, 4),
        "validation_pnl": round(best_val_pnl, 4),
        "test_pnl": round(final_test_pnl, 4),
    }


def plot_pnl_vs_theta(client=None):
    """
    Plot PnL_validation(θ) for all taus combined and save to pnl_vs_theta.png.
    """
    if not task3.MODELS:
        task3.train_all_models()

    val_df = task3.VAL_DF
    label = "All Clients Combined"

    if client is not None:
        val_df = val_df[val_df["Name"] == client]
        label = f"Client {client}"

    plt.figure(figsize=(10, 5))
    plt.grid(True, color='#EEEEEE', linestyle='-', linewidth=1)
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(TAUS)))
    
    for i, tau in enumerate(TAUS):
        probs = _get_probs(val_df, tau)
        pnl = _trade_pnl(val_df, tau)
        curve = _sweep_theta(probs, pnl, THETA_GRID)

        best_idx = int(np.argmax(curve))
        theta_star = THETA_GRID[best_idx]
        best_pnl = curve[best_idx]

        plt.plot(THETA_GRID, curve, color=colors[i], label=f"τ={tau}", linewidth=1.5)
        plt.scatter(theta_star, best_pnl, color=colors[i], s=30, zorder=5)

    plt.xlabel("θ (externalization threshold)")
    plt.ylabel("Validation PnL")
    plt.title(f"PnL_validation(θ) - {label}", fontweight="bold")
    plt.legend(loc="lower right", ncol=3)
    plt.tight_layout()

    out_path = SCRIPT_DIR / "pnl_vs_theta.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved plot → {out_path}")


# ── CSV builder ──────────────────────────────────────────

def build_task4_results():
    """Generate task4_results.csv in the required submission format."""
    if not task3.MODELS:
        task3.train_all_models()

    clients = sorted(task3.RAW_DF["Name"].dropna().unique())
    rows = []

    for name in clients:
        for tau in TAUS:
            res = optimal_threshold(tau=tau, client=name)
            rows.append({
                "client": f"Client{name}",
                "τ": tau,
                "θ*": res["theta"],
                "final_pnl": res["test_pnl"],
            })

    result = pd.DataFrame(rows)
    out_path = SCRIPT_DIR / "task4_results.csv"
    result.to_csv(out_path, index=False)

    print(f"\nSaved → {out_path}\n")
    print(result.to_string(index=False))
    return result


# ── main ─────────────────────────────────────────────────

if __name__ == "__main__":
    build_task4_results()

    # save plot for all taus combined
    plot_pnl_vs_theta()
