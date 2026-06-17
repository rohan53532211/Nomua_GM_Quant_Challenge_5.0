import sys
import math
import hashlib
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any

import numpy as np
import pandas as pd


# Quoting parameters

# Base spread: how many multiples of sigma to charge as baseline half-spread
K_BASE = 1.0

# Adversity premium: extra sigma per unit of adversity score
K_ADV = 1.5

# Inventory management parameters
K_INV = 2.5         # skew intensity in sigma units
I_SCALE = 200.0     # inventory saturation scale for tanh(I / I_SCALE)

# End-of-day urgency
K_EOD = 8.0         # amplifier at eta = 1
P_EOD = 2.5         # ramp exponent

# Regulatory / constraint constants
C_MIN = 0.5         # minimum half-spread = c_min * sigma
DELTA_MAX_BPS = 50  # maximum half-spread in basis points


# Task 5 quote function


def quote(inventory: float, sigma: float, alpha: float, eta: float) -> Tuple[float, float]:
    
    sigma = max(float(sigma), 1e-8)
    alpha = max(0.0, min(1.0, float(alpha)))
    eta = max(0.0, min(1.0, float(eta)))

    # 1) Base spread
    delta_base = K_BASE * sigma

    # 2) Adversity premium
    delta_adv = K_ADV * alpha * sigma

    # 3) Inventory skew (saturating)
    #    Positive inventory -> widen bid, tighten ask
    #    Negative inventory -> tighten bid, widen ask
    eod_amplifier = 1.0 + K_EOD * (eta ** P_EOD)
    inv_signal = math.tanh(inventory / I_SCALE)
    skew = K_INV * inv_signal * sigma * eod_amplifier

    # 4) Combine
    #    Long inventory => discourage more buys (wider bid) and encourage sells (tighter ask)
    delta_bid = delta_base + delta_adv + skew
    delta_ask = delta_base + delta_adv - skew

    # 5) Clip to bounds
    delta_min = C_MIN * sigma
    delta_max = DELTA_MAX_BPS / 10000.0  # 50 bps normalized cap

    delta_bid = max(delta_min, min(delta_max, delta_bid))
    delta_ask = max(delta_min, min(delta_max, delta_ask))

    return (float(delta_bid), float(delta_ask))

# Helpers


def _compute_realized_vol(mid_prices: List[float], n: int = 20) -> float:

    if len(mid_prices) < n + 1:
        return 3.0e-4  # reasonable default

    recent = np.asarray(mid_prices[-(n + 1):], dtype=float)
    prev = recent[:-1]
    curr = recent[1:]

    valid = prev != 0
    if not np.any(valid):
        return 3.0e-4

    rets = np.zeros_like(curr)
    rets[valid] = (curr[valid] - prev[valid]) / prev[valid]
    return float(np.sqrt(np.mean(rets ** 2)))


def _stable_seed(day_date: Any, idx: int) -> int:

    s = f"{day_date}_{idx}".encode("utf-8")
    digest = hashlib.md5(s).hexdigest()
    return int(digest[:8], 16)


def _load_task3_alpha(df: pd.DataFrame, verbose: bool = False) -> np.ndarray:

    try:
        SCRIPT_DIR = Path(__file__).parent

        sys.path.insert(0, str(SCRIPT_DIR))

        import task_3 as task3

        if not task3.MODELS:
            task3.train_all_models()

        # Use Task 3's own feature engineering
        feat_df = task3._engineer_features(df.copy())
        X_all = task3._feature_frame(feat_df)

        # Average adversity probability across all horizons
        probs = []
        for tau in [5, 10, 15, 20, 25, 30]:
            model = task3.MODELS[tau]["model"]
            probs.append(model.predict_proba(X_all)[:, 1])

        alpha_all = np.mean(np.vstack(probs), axis=0)

        if verbose:
            print("✓ Task 3 model loaded successfully")
            print(f"✓ alpha mean={alpha_all.mean():.4f}, std={alpha_all.std():.4f}")

        return alpha_all.astype(float)

    except Exception as e:
        if verbose:
            print(f"⚠ Could not load Task 3 model: {e}")
            print("  Falling back to client-level toxicity priors.")

        toxicity_map = {
            "A": 0.417,
            "B": 0.433,
            "C": 0.459,
            "D": 0.518,
            "E": 0.548,
            "F": 0.619,
        }
        return df["Name"].map(toxicity_map).fillna(0.5).to_numpy(dtype=float)


# Backtesting engine


def validate_quote(
    data_path: Optional[str] = None,
    lambda_fill: float = 0.7,
    gamma_fill: float = 1.5,
    phi_penalty: float = 0.01,
    n_vol_window: int = 20,
    closing_weights: Optional[List[float]] = None,
    verbose: bool = True,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    
    if data_path is None:
        data_path = str(Path(__file__).with_name("trade_data.csv"))

    df = pd.read_csv(data_path)

    # Parse and sort
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["time_dt"] = pd.to_datetime(df["time"], format="%H:%M:%S", errors="coerce")
    df = df.sort_values(["Date", "time_dt"]).reset_index(drop=True)

    required_cols = [
        "Date", "time_dt", "Name", "Side", "Volume", "Trade Price", "M0",
        "Spread", "M5", "M10", "M15", "M20", "M25", "M30"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    taus = [5, 10, 15, 20, 25, 30]
    if closing_weights is None:
        closing_weights = [1.0 / 6.0] * 6
    if len(closing_weights) != 6:
        raise ValueError("closing_weights must have length 6.")

    # Trading hours for eta
    t_open_seconds = 9 * 3600 + 30 * 60
    t_close_seconds = 16 * 3600
    day_length = t_close_seconds - t_open_seconds

    # Precompute alpha from Task 3
    alpha_all = _load_task3_alpha(df, verbose=verbose)

    unique_dates = sorted(df["Date"].dt.date.dropna().unique())
    daily_results = []

    for day_date in unique_dates:
        day_mask = df["Date"].dt.date == day_date
        day_df = df.loc[day_mask].copy().reset_index(drop=True)

        if len(day_df) < n_vol_window + 1:
            continue

        inventory = 0.0
        mid_prices: List[float] = []
        day_sigmas: List[float] = []
        gross_pnl = 0.0
        fills = 0
        total_trades = len(day_df)

        for idx in range(len(day_df)):
            row = day_df.iloc[idx]
            mid = float(row["M0"])
            side = int(row["Side"])  # +1 client buys, -1 client sells
            volume = float(row["Volume"])

            mid_prices.append(mid)

            # Realized volatility
            sigma = _compute_realized_vol(mid_prices, n=n_vol_window)
            day_sigmas.append(sigma)

            # Elapsed fraction of day
            t = row["time_dt"]
            trade_seconds = int(t.hour) * 3600 + int(t.minute) * 60 + int(t.second)
            eta = (trade_seconds - t_open_seconds) / day_length
            eta = max(0.0, min(1.0, float(eta)))

            # Adversity score from Task 3
            alpha = float(alpha_all[day_df.index[idx] + df.index[day_mask][0]])

            # Quote
            delta_bid, delta_ask = quote(inventory, sigma, alpha, eta)

            # Which side of our quote is hit?
            # client buys -> we sell at ask
            # client sells -> we buy at bid
            if side == 1:
                delta_side = delta_ask
                our_side = -1
                fill_price = mid + delta_ask
            else:
                delta_side = delta_bid
                our_side = 1
                fill_price = mid - delta_bid

            # Fill probability
            if sigma > 1e-10:
                fill_prob = lambda_fill * math.exp(-gamma_fill * delta_side / sigma)
            else:
                fill_prob = lambda_fill
            fill_prob = max(0.0, min(1.0, fill_prob))

            # Deterministic pseudo-random fill simulation
            seed = _stable_seed(day_date, idx)
            rng = np.random.default_rng(seed)
            filled = rng.random() < fill_prob

            if filled:
                fills += 1
                inventory += our_side * volume

                trade_pnl = 0.0
                for i, tau in enumerate(taus):
                    m_tau = float(row[f"M{tau}"])
                    pnl_tau = our_side * volume * (m_tau - fill_price)
                    trade_pnl += closing_weights[i] * pnl_tau

                gross_pnl += trade_pnl

        # End-of-day penalty
        avg_sigma = float(np.mean(day_sigmas)) if day_sigmas else 3.0e-4
        penalty = float(phi_penalty * (inventory ** 2) * avg_sigma)

        net_pnl = gross_pnl - penalty
        fill_rate = fills / total_trades if total_trades > 0 else 0.0

        daily_results.append({
            "date": day_date,
            "trades": total_trades,
            "fills": fills,
            "fill_rate": fill_rate,
            "gross_pnl": gross_pnl,
            "penalty": penalty,
            "net_pnl": net_pnl,
            "end_inventory": inventory,
        })

    daily_df = pd.DataFrame(daily_results)

    if daily_df.empty:
        raise RuntimeError("No valid trading days were backtested.")

    daily_pnls = daily_df["net_pnl"].to_numpy(dtype=float)

    total_pnl = float(daily_df["gross_pnl"].sum())
    total_penalty = float(daily_df["penalty"].sum())
    net_pnl = float(daily_df["net_pnl"].sum())

    sigma_portfolio = float(np.std(daily_pnls, ddof=1)) if len(daily_pnls) > 1 else 1.0
    sigma_floor = float(abs(net_pnl) / (len(daily_pnls) * 3)) if len(daily_pnls) > 0 else 1.0
    denom = max(sigma_portfolio, sigma_floor)
    sharpe_like = net_pnl / denom if denom > 0 else 0.0

    cum_pnl = np.cumsum(daily_pnls)
    running_max = np.maximum.accumulate(cum_pnl)
    drawdowns = running_max - cum_pnl
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    results = {
        "total_pnl": round(total_pnl, 4),
        "total_penalty": round(total_penalty, 4),
        "net_pnl": round(net_pnl, 4),
        "sharpe": round(float(sharpe_like), 4),
        "max_drawdown": round(max_drawdown, 4),
        "avg_fill_rate": round(float(daily_df["fill_rate"].mean()), 4),
        "avg_abs_end_inventory": round(float(daily_df["end_inventory"].abs().mean()), 2),
        "num_days": int(len(daily_results)),
    }

    if verbose:
        print("\n" + "=" * 65)
        print("  TASK 5 – QUOTING STRATEGY BACKTEST RESULTS")
        print("=" * 65)
        print(f"\n  Simulation Parameters:")
        print(f"    λ (baseline fill rate)   = {lambda_fill}")
        print(f"    γ (fill decay)           = {gamma_fill}")
        print(f"    φ (inventory penalty)    = {phi_penalty}")
        print(f"    N (vol window)           = {n_vol_window}")

        print(f"\n  Strategy Parameters:")
        print(f"    k_base (base spread)     = {K_BASE}")
        print(f"    k_adv  (adversity prem)  = {K_ADV}")
        print(f"    k_inv  (inventory skew)  = {K_INV}")
        print(f"    I_scale (inv normalize)  = {I_SCALE}")
        print(f"    k_eod  (EOD amplifier)   = {K_EOD}")
        print(f"    p_eod  (EOD exponent)    = {P_EOD}")

        print(f"\n  Performance Metrics:")
        print(f"    Total Gross PnL          = {results['total_pnl']:>14,.4f}")
        print(f"    Total Penalty            = {results['total_penalty']:>14,.4f}")
        print(f"    Net PnL                  = {results['net_pnl']:>14,.4f}")
        print(f"    Sharpe-like Score        = {results['sharpe']:>14,.4f}")
        print(f"    Max Drawdown             = {results['max_drawdown']:>14,.4f}")
        print(f"    Avg Fill Rate            = {results['avg_fill_rate']:>14.2%}")
        print(f"    Avg |End-of-Day Inv|     = {results['avg_abs_end_inventory']:>14,.2f}")
        print(f"    Trading Days             = {results['num_days']}")

        print(f"\n  Daily PnL Breakdown:")
        print(f"  {'Date':<12} {'Trades':>7} {'Fills':>7} {'Fill%':>7} "
              f"{'Gross PnL':>12} {'Penalty':>10} {'Net PnL':>12} {'End Inv':>10}")
        print(f"  {'-' * 81}")
        for _, row in daily_df.iterrows():
            print(f"  {str(row['date']):<12} {int(row['trades']):>7} {int(row['fills']):>7} "
                  f"{row['fill_rate']:>6.1%} {row['gross_pnl']:>12,.4f} "
                  f"{row['penalty']:>10,.4f} {row['net_pnl']:>12,.4f} "
                  f"{row['end_inventory']:>10,.1f}")

        print(f"\n  {'=' * 65}")

    if save_path is None:
        save_path = str(Path(__file__).with_name("task5_backtest_results.csv"))
    daily_df.to_csv(save_path, index=False)

    if verbose:
        print(f"\n  Results saved → {save_path}")

    return results


# Sensitivity analysis


def sensitivity_analysis(verbose: bool = True) -> None:
    """
    Run the backtest over a grid of (λ, γ, φ) to demonstrate robustness.
    """
    configs = [
        {"lambda_fill": 0.5, "gamma_fill": 1.0, "phi_penalty": 0.005},
        {"lambda_fill": 0.5, "gamma_fill": 1.5, "phi_penalty": 0.01},
        {"lambda_fill": 0.7, "gamma_fill": 1.0, "phi_penalty": 0.01},
        {"lambda_fill": 0.7, "gamma_fill": 1.5, "phi_penalty": 0.01},
        {"lambda_fill": 0.7, "gamma_fill": 2.0, "phi_penalty": 0.01},
        {"lambda_fill": 0.7, "gamma_fill": 1.5, "phi_penalty": 0.05},
        {"lambda_fill": 0.9, "gamma_fill": 1.0, "phi_penalty": 0.001},
        {"lambda_fill": 0.9, "gamma_fill": 2.0, "phi_penalty": 0.02},
    ]

    rows = []
    for cfg in configs:
        if verbose:
            label = f"λ={cfg['lambda_fill']}, γ={cfg['gamma_fill']}, φ={cfg['phi_penalty']}"
            print(f"\n  Running: {label}")

        res = validate_quote(
            lambda_fill=cfg["lambda_fill"],
            gamma_fill=cfg["gamma_fill"],
            phi_penalty=cfg["phi_penalty"],
            verbose=False,
        )
        rows.append({
            "λ": cfg["lambda_fill"],
            "γ": cfg["gamma_fill"],
            "φ": cfg["phi_penalty"],
            "net_pnl": res["net_pnl"],
            "sharpe": res["sharpe"],
            "max_dd": res["max_drawdown"],
            "fill_rate": res["avg_fill_rate"],
            "avg_end_inv": res["avg_abs_end_inventory"],
        })

    result_df = pd.DataFrame(rows)

    print("\n" + "=" * 90)
    print("  SENSITIVITY ANALYSIS – Strategy Robustness Across Hidden Parameters")
    print("=" * 90)
    print(result_df.to_string(index=False))

    out_path = Path(__file__).with_name("task5_sensitivity.csv")
    result_df.to_csv(out_path, index=False)
    print(f"\n  Saved → {out_path}")


# Main


if __name__ == "__main__":
    print("=" * 65)
    print("  Task 5: Dynamic Quoting Under Inventory Pressure")
    print("=" * 65)

    results = validate_quote(verbose=True)

    print("\n\nRunning sensitivity analysis across parameter regimes...")
    sensitivity_analysis(verbose=True)