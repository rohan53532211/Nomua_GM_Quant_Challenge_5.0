# Nomura Global Markets Quant Challenge 5.0

> A comprehensive submission for the **Nomura Global Markets Quant Challenge 5.0**, covering three distinct problem domains: quantitative reasoning (MCQs), interest-rate curve construction & swap pricing, and FX market-making with adversity-aware quoting strategies.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Question 1 — Quantitative MCQs](#question-1--quantitative-mcqs)
- [Question 2 — Interest Rate Curve Construction & Swap Pricing](#question-2--interest-rate-curve-construction--swap-pricing)
- [Question 3 — FX Market Making & Adverse Selection](#question-3--fx-market-making--adverse-selection)
  - [Task 1: Client Adversity Analysis](#task-1-client-adversity-analysis)
  - [Task 2: Client Profitability & Spread Recommendation](#task-2-client-profitability--spread-recommendation)
  - [Task 3: Adversity Prediction Model](#task-3-adversity-prediction-model)
  - [Task 4: Optimal Externalization Threshold](#task-4-optimal-externalization-threshold)
  - [Task 5: Dynamic Quoting Under Inventory Pressure](#task-5-dynamic-quoting-under-inventory-pressure)
- [Tech Stack](#tech-stack)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Results Summary](#results-summary)
- [License](#license)

---

## Overview

This repository contains solutions to three questions from the Nomura Global Markets Quant Challenge 5.0:

| Question | Domain | Language |
|----------|--------|----------|
| **Question 1** | Probability, Statistics, ML & Finance MCQs | N/A (CSV submission) |
| **Question 2** | Yield Curve Bootstrapping, Swap Pricing & Risk Analytics | C++ |
| **Question 3** | FX Market Making — Adversity Analysis, ML Classification, Externalization & Quoting | Python |

---

## Repository Structure

```
Nomura_quant_challenge_6.0/
├── README.md
├── Question_1/
│   ├── Question1.pdf            # Problem statement (10 MCQs)
│   └── sample.csv               # Submitted answers
│
├── Question_2/
│   ├── solution.cpp             # Full C++ implementation (~1075 lines)
│   ├── Output.csv               # Generated output (17 rows × 4 columns)
│   └── Report_Question_2.docx   # Detailed write-up
│
└── Question_3/
    ├── trade_data.csv           # Input dataset (FX trade stream)
    ├── task_1.py                # Task 1: Client adversity profiling
    ├── task_2.py                # Task 2: Profitability & spread recommendation
    ├── task_3.py                # Task 3: XGBoost adversity classifier
    ├── task_4.py                # Task 4: Optimal externalization threshold
    ├── task_5.py                # Task 5: Dynamic quoting strategy + backtest
    ├── task1_results.csv        # Task 1 output
    ├── task2_results.csv        # Task 2 output
    ├── task3_results.csv        # Task 3 output (model metrics)
    ├── task4_results.csv        # Task 4 output (θ* per client per τ)
    ├── Task 1 Report.docx       # Task 1 write-up
    ├── Task 2 Report.docx       # Task 2 write-up
    ├── Task 3 Report.docx       # Task 3 write-up
    ├── Task 4 Report.docx       # Task 4 write-up
    └── Task 5 Report.docx       # Task 5 write-up
```

---

## Question 1 — Quantitative MCQs

**Problem:** 10 multiple-choice questions spanning probability, statistics, machine learning, and quantitative finance.

**Topics covered:**
- Conditional expectation of bivariate normals
- Order statistics of uniform random variables
- Geometric distribution variance
- Poisson factorial moments
- Omitted variable bias in OLS
- Gradient boosting mechanics
- L1 vs L2 regularization (sparsity)
- Combinatorial expectation (urn problem)
- Binomial tree time complexity for American options
- Hook-based grid optimization puzzle

**Output:** [`Question_1/sample.csv`](Question_1/sample.csv) — a two-column CSV with problem number and selected response.

---

## Question 2 — Interest Rate Curve Construction & Swap Pricing

**Problem:** Build a modular system that constructs interest-rate discount curves from market quotes (cash deposit rates and par swap rates), prices a new swap, and computes analytical risk sensitivities.

### Architecture

```
Market Quotes → Curve Bootstrapping → Discount Curve → Swap Pricing → Risk Analysis
```

### Key Components (C++)

| Class | Responsibility |
|-------|---------------|
| `csv_reader` | Parses input CSV into `maturity_rate` and `new_swap` structs |
| `interpolator` (abstract) | Defines the interpolation interface |
| `linear_interpolator` | Log-space linear interpolation of discount factors |
| `average_quadratic_interpolator` | Averaged Lagrange quadratic interpolation in log-space |
| `discount_curve` | Stores bootstrapped nodes and interpolates DFs at arbitrary times |
| `cash_bootstrapper` | Bootstraps the deposit (cash) curve from deposit rates |
| `swap_bootstrapper` | Bootstraps the swap curve iteratively from par swap rates |
| `swap_pricer` | Prices a fixed-for-floating swap (PV and par swap rate) |
| `risk_vector` | Computes analytical ∂PV/∂(market quote) via chain-rule sensitivities |

### Output Format (17 rows × 4 columns)

Each column corresponds to one of four curve × interpolation combinations:

| Column | Curve | Interpolation |
|--------|-------|--------------|
| 1 | Cash | Linear |
| 2 | Cash | Avg. Quadratic |
| 3 | Swap | Linear |
| 4 | Swap | Avg. Quadratic |

- **Row 1:** Discount factor at the query time
- **Row 2:** Present value (PV) of the new swap
- **Row 3:** Par swap rate
- **Rows 4–17:** Analytical risk vector (∂PV/∂quote for each market maturity)

### Compilation & Execution

```bash
cd Question_2
g++ -std=c++17 -O2 -o solution solution.cpp
./solution
```

This reads `Input.csv` (if present) and writes `Output.csv`.

---

## Question 3 — FX Market Making & Adverse Selection

This question simulates a **Liquidity Provider (LP)** in an FX market receiving trade requests from six clients (A–F). The LP must decide which trades to internalize vs. externalize, and how to quote spreads — all while managing inventory risk and adverse selection.

The dataset (`trade_data.csv`) contains trade-level data with columns: `Date`, `time`, `Name` (client), `Side` (+1/−1), `Volume`, `Trade Price`, `M0` (current mid), `Spread`, and future mid-prices `M5` through `M30`.

---

### Task 1: Client Adversity Analysis

**Objective:** Compute each client's **adversity percentage** — the fraction of trades that result in a loss for the LP — at each horizon τ ∈ {5, 10, 15, 20, 25, 30}.

**Method:**
- LP PnL per trade: `Side × Volume × (M_τ − Trade Price)`
- A trade is **adverse** when PnL < 0
- Adversity % = proportion of adverse trades

**Key Findings:**
| Client | Toxicity Level | Adversity at τ=30 |
|--------|---------------|-------------------|
| A | Low | ~41.7% |
| B | Low | ~43.3% |
| C | Moderate | ~45.9% |
| D | Moderate-High | ~51.7% |
| E | High | ~54.8% |
| F | Very High | ~61.9% |

```bash
cd Question_3
python3 task_1.py
# Generates: task1_results.csv
```

---

### Task 2: Client Profitability & Spread Recommendation

**Objective:** Classify each client as **profitable** or **costly** for the LP, and recommend a minimum half-spread δ* that would make trading with costly clients break-even.

**Functions:**
- `expected_pnl(client, tau)` — computes per-horizon and aggregate expected PnL
- `classify_client(client)` — returns `"profitable"` or `"costly"`
- `min_half_spread(client)` — computes the minimum δ* to break even

**Results:**

| Client | Classification | Recommended δ* |
|--------|---------------|----------------|
| A | Profitable | 0.0 |
| B | Profitable | 0.0 |
| C | Profitable | 0.0 |
| D | Profitable | 0.0096 |
| E | Costly | 0.019 |
| F | Costly | 0.033 |

```bash
cd Question_3
python3 task_2.py
# Generates: task2_results.csv
```

---

### Task 3: Adversity Prediction Model

**Objective:** Train a machine learning model to predict, at trade time, the probability that a trade will be adverse for the LP.

**Approach:**
- **Model:** XGBoost binary classifier (one per horizon τ)
- **Split:** Date-based chronological split (60% train / 20% validation / 20% test) — no look-ahead bias
- **Features:**

| Category | Features |
|----------|---------|
| Raw | `Side`, `Volume`, `Trade Price`, `M0`, `Spread` |
| Derived | `trade_minus_m0`, `trade_minus_m0_pct`, `spread_over_m0`, `log_volume`, `signed_spread` |
| Client-level | `client_toxicity` (from Task 1 adversity averages) |
| Categorical | `Name` (one-hot encoded) |

**Performance (averaged across all τ):**

| Split | Accuracy | Precision | Recall | Log Loss |
|-------|----------|-----------|--------|----------|
| Train | 0.574 | 0.602 | 0.271 | 0.676 |
| Validation | 0.555 | 0.527 | 0.248 | 0.685 |
| Test | 0.558 | 0.518 | 0.251 | 0.685 |

**Key API:**
```python
from task_3 import predict_adversity, compute_metrics

# Predict adversity probability for a single trade
prob = predict_adversity(
    tau=10,
    Name="F", Side=1, Volume=100,
    Trade_Price=1.25, M0=1.2498, Spread=0.0003
)

# Get metrics table
metrics_df = compute_metrics()
```

```bash
cd Question_3
python3 task_3.py
# Generates: task3_results.csv
```

---

### Task 4: Optimal Externalization Threshold

**Objective:** For each client and horizon, find the optimal threshold θ* such that trades with predicted adversity P(adverse) > θ are externalized (hedged), while the rest are internalized.

**Method:**
1. Use the Task 3 model to score each validation trade with P(adverse)
2. Sweep θ ∈ [0, 1] and compute total PnL of internalized trades (those with P ≤ θ)
3. Select θ* = argmax(PnL_validation)
4. Evaluate the chosen θ* on the held-out test set

**Key Insight:**
- **Low θ** → over-externalization: safe but misses profitable trades
- **High θ** → under-externalization: captures more trades but retains toxic flow
- The optimal θ* balances these trade-offs and varies by client toxicity

The script also generates a visualization (`pnl_vs_theta.png`) showing PnL curves for all horizons.

```bash
cd Question_3
python3 task_4.py
# Generates: task4_results.csv, pnl_vs_theta.png
```

---

### Task 5: Dynamic Quoting Under Inventory Pressure

**Objective:** Design a quoting strategy that dynamically adjusts bid/ask half-spreads based on real-time signals.

**Quote Function:**
```
δ_bid = δ_base + δ_adv + skew
δ_ask = δ_base + δ_adv − skew
```

Where:
- **δ_base** = `k_base × σ` — baseline spread proportional to realized volatility
- **δ_adv** = `k_adv × α × σ` — adversity premium using Task 3's predicted adversity score
- **skew** = `k_inv × tanh(I / I_scale) × σ × (1 + k_eod × η^p_eod)` — inventory-dependent skew with end-of-day urgency amplifier

Both half-spreads are clipped to `[c_min × σ, 50 bps]`.

**Strategy Parameters:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `k_base` | 1.0 | Base spread multiplier |
| `k_adv` | 1.5 | Adversity premium intensity |
| `k_inv` | 2.5 | Inventory skew intensity |
| `I_scale` | 200.0 | Inventory saturation scale |
| `k_eod` | 8.0 | End-of-day urgency amplifier |
| `p_eod` | 2.5 | EOD ramp exponent |
| `c_min` | 0.5 | Minimum half-spread (in σ units) |

**Backtest Results (baseline regime):**

| Metric | Value |
|--------|-------|
| Net PnL | +3,457.18 |
| Sharpe-like Score | 14.68 |
| Max Drawdown | 480.79 |
| Avg Fill Rate | 8.21% |
| Avg End-of-Day Inventory | 52.64 units |

The script also runs a **sensitivity analysis** across 8 different (λ, γ, φ) parameter regimes to demonstrate strategy robustness.

```bash
cd Question_3
python3 task_5.py
# Generates: task5_backtest_results.csv, task5_sensitivity.csv
```

---

## Tech Stack

### Question 2 (C++)
- **Language:** C++17
- **Concepts:** OOP with abstract interfaces, curve bootstrapping, Lagrange interpolation, analytical risk sensitivities
- **Build:** `g++` (no external dependencies)

### Question 3 (Python)
| Package | Purpose |
|---------|---------|
| `pandas` | Data loading, manipulation, date-based splitting |
| `numpy` | Numerical operations, array processing |
| `scikit-learn` | OneHotEncoder, ColumnTransformer, Pipeline, classification metrics |
| `xgboost` | XGBClassifier for adversity prediction |
| `matplotlib` | PnL vs. θ visualization |

---

## Setup & Installation

### Prerequisites
- **Python 3.8+** (tested on 3.14)
- **g++** with C++17 support (for Question 2)

### Install Python Dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib
```

### Clone the Repository

```bash
git clone https://github.com/<your-username>/Nomura_quant_challenge_6.0.git
cd Nomura_quant_challenge_6.0
```

---

## How to Run

### Question 1
No code to run — answers are pre-filled in `Question_1/sample.csv`.

### Question 2
```bash
cd Question_2
g++ -std=c++17 -O2 -o solution solution.cpp
./solution
# Reads Input.csv → Writes Output.csv
```

### Question 3

Run all tasks sequentially (each task builds on the previous):

```bash
cd Question_3

# Task 1: Client adversity profiling
python3 task_1.py

# Task 2: Profitability classification & spread recommendation
python3 task_2.py

# Task 3: Train adversity prediction models (XGBoost)
python3 task_3.py

# Task 4: Find optimal externalization thresholds (uses Task 3 models)
python3 task_4.py

# Task 5: Run quoting strategy backtest + sensitivity analysis (uses Task 3 models)
python3 task_5.py
```

> **Note:** Tasks 4 and 5 automatically import and train Task 3 models if they haven't been loaded yet. All scripts use relative path resolution, so they must be run from the `Question_3/` directory or the scripts will resolve paths relative to their own location.

---

## Results Summary

### Question 1
10 MCQ responses submitted covering probability, statistics, ML, and finance.

### Question 2
Bootstrapped cash and swap discount curves using both linear and averaged-quadratic interpolation in log-space. Priced a fixed-for-floating swap and computed full analytical risk vectors (∂PV/∂market quote) for 14 market maturities across all 4 curve–interpolation combinations.

### Question 3
Built an end-to-end FX market-making analytics pipeline:
1. **Profiled** client toxicity — Client F is the most toxic (~62% adverse trades), Client A the least (~42%)
2. **Classified** clients and recommended break-even spreads for costly ones (E, F)
3. **Trained** XGBoost classifiers achieving ~55.5% accuracy on adverse trade prediction (above the ~50% random baseline)
4. **Optimized** client-specific externalization thresholds θ* that maximize PnL by balancing internalization gains against adverse selection losses
5. **Designed** a dynamic quoting strategy with adversity-aware pricing, non-linear inventory skewing, and end-of-day urgency — achieving a Sharpe-like score of 14.68 across the backtest period

---

## License

This repository is a submission for the Nomura Global Markets Quant Challenge 5.0 and is intended for academic and competition purposes only.
