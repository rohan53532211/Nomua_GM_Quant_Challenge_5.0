import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, log_loss
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# Config

DATA_PATH = Path(__file__).with_name("trade_data.csv")
TAUS = [5, 10, 15, 20, 25, 30]
RANDOM_STATE = 42

# Feature columns used for training (no leakage)
BASE_NUMERIC_FEATURES = [
    "Side",
    "Volume",
    "Trade Price",
    "M0",
    "Spread",
]
CATEGORICAL_FEATURES = ["Name"]

# Derived features created from the raw columns above.
DERIVED_FEATURES = [
    "trade_minus_m0",
    "trade_minus_m0_pct",
    "spread_over_m0",
    "log_volume",
    "signed_spread",
    "client_toxicity",
]

# Global state populated by train_all_models()
RAW_DF: Optional[pd.DataFrame] = None
TRAIN_DF: Optional[pd.DataFrame] = None
VAL_DF: Optional[pd.DataFrame] = None
TEST_DF: Optional[pd.DataFrame] = None
MODELS: Dict[int, Dict[str, Any]] = {}
FEATURE_COLUMNS: List[str] = []


# Data prep

def _load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = [
        "Date", "time", "Name", "Side", "Volume",
        "Trade Price", "M0", "Spread",
        "M5", "M10", "M15", "M20", "M25", "M30"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse date/time for feature engineering and date-based split
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S", errors="coerce").dt.time

    if df["Date"].isna().any():
        raise ValueError("Some Date values could not be parsed.")

    # Ensure the side is numeric (+1 / -1)
    df["Side"] = pd.to_numeric(df["Side"], errors="coerce")
    if df["Side"].isna().any():
        raise ValueError("Some Side values could not be parsed as numeric.")

    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()

    out["trade_minus_m0"] = (out["Trade Price"] - out["M0"])

    out["trade_minus_m0_pct"] = ((out["Trade Price"] - out["M0"])/ out["M0"].replace(0, np.nan))

    out["spread_over_m0"] = (out["Spread"]/ out["M0"].replace(0, np.nan))

    out["log_volume"] = np.log1p(out["Volume"])

    out["signed_spread"] = (out["Side"]* out["Spread"])

    toxicity_map = {            #average adversity of the clients from task 1 data
        "A": 0.417,             
        "B": 0.433,
        "C": 0.459,
        "D": 0.518,
        "E": 0.548,
        "F": 0.619,
    }

    out["client_toxicity"] = (out["Name"].map(toxicity_map))

    out = out.replace([np.inf, -np.inf],np.nan)

    out = out.fillna(0)

    return out


def _make_label(df: pd.DataFrame, tau: int) -> pd.Series:
    mid_col = f"M{tau}"
    pnl = df["Side"] * df["Volume"] * (df[mid_col] - df["Trade Price"])
    return (pnl < 0).astype(int)


def _split_by_date(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_dates = np.array(sorted(df["Date"].dropna().dt.date.unique()))
    n_dates = len(unique_dates)
    if n_dates < 3:
        raise ValueError("Need at least 3 unique dates for train/validation/test split.")

    n_train = int(np.floor(train_frac * n_dates))
    n_val = int(np.floor(val_frac * n_dates))
    # Ensure all splits are non-empty
    n_train = max(n_train, 1)
    n_val = max(n_val, 1)
    if n_train + n_val >= n_dates:
        n_val = max(1, n_dates - n_train - 1)

    train_dates = set(unique_dates[:n_train])
    val_dates = set(unique_dates[n_train:n_train + n_val])
    test_dates = set(unique_dates[n_train + n_val:])

    train_df = df[df["Date"].dt.date.isin(train_dates)].copy()
    val_df = df[df["Date"].dt.date.isin(val_dates)].copy()
    test_df = df[df["Date"].dt.date.isin(test_dates)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of train/validation/test splits is empty. Check the date range.")

    return train_df, val_df, test_df


# Model helpers

def _build_model() -> Pipeline:
    numeric_features = BASE_NUMERIC_FEATURES + DERIVED_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=1,
        reg_lambda=1.0,
        reg_alpha=0.0,
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", clf),
    ])


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES
    return df[cols].copy()


def _predict_proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _compute_binary_metrics(y_true: np.ndarray, p_hat: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (p_hat >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, p_hat, labels=[0, 1])),
    }


# Training

def train_all_models() -> None:
    global RAW_DF, TRAIN_DF, VAL_DF, TEST_DF, MODELS, FEATURE_COLUMNS

    raw = _load_data()
    feat = _engineer_features(raw)
    train_df, val_df, test_df = _split_by_date(feat, train_frac=0.6, val_frac=0.2)

    RAW_DF = feat
    TRAIN_DF = train_df
    VAL_DF = val_df
    TEST_DF = test_df
    FEATURE_COLUMNS = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES

    MODELS = {}

    X_train = _feature_frame(train_df)

    for tau in TAUS:
        y_train = _make_label(train_df, tau).to_numpy()
        model = _build_model()
        model.fit(X_train, y_train)
        MODELS[tau] = {"model": model}

    # Store split metric table for convenience
    results = compute_metrics()
    results.to_csv(Path(__file__).with_name("task3_results.csv"), index=True)


# =========================================================
# Required interfaces
# =========================================================
def predict_adversity(*args, **kwargs) -> float:

    if not MODELS:
        train_all_models()

    tau = kwargs.get("tau", None)
    if tau is None and len(args) > 0:
        # Accept the last positional arg as tau if it is an int
        maybe_tau = args[-1]
        if isinstance(maybe_tau, int):
            tau = maybe_tau
    if tau is None:
        raise ValueError("predict_adversity requires a 'tau' argument.")
    if tau not in TAUS:
        raise ValueError(f"tau must be one of {TAUS}, got {tau}")

    model = MODELS[tau]["model"]

    row = kwargs.get("row", None)
    features = kwargs.get("features", None)

    if row is not None:
        if isinstance(row, pd.Series):
            row = row.to_dict()
        features = row

    if features is None:
        # Build from keyword args
        required = ["Name", "Side", "Volume", "Trade Price", "M0", "Spread"]
        alias_map = {
            "Name": ["Name", "client"],
            "Side": ["Side", "side"],
            "Volume": ["Volume", "volume"],
            "Trade Price": ["Trade Price", "trade_price", "TP"],
            "M0": ["M0", "m0"],
            "Spread": ["Spread", "spread"],
        }
        features = {}
        for col in required:
            found = None
            for alias in alias_map[col]:
                if alias in kwargs:
                    found = kwargs[alias]
                    break
            if found is None:
                raise ValueError(f"Missing feature '{col}' for predict_adversity.")
            features[col] = found

    if not isinstance(features, dict):
        raise TypeError("features/row must be a dict-like object with the required columns.")

    # Add engineered features
    temp = pd.DataFrame([features])
    if "Date" not in temp.columns:
        temp["Date"] = pd.Timestamp("2025-01-01")
    if "time" not in temp.columns:
        temp["time"] = "09:30:00"

    temp = _engineer_features(temp)
    X = _feature_frame(temp)
    return float(_predict_proba(model, X)[0])


def compute_metrics(*args, **kwargs) -> pd.DataFrame:

    if not MODELS:
        train_all_models()

    split_frames = {
        "train": TRAIN_DF,
        "validation": VAL_DF,
        "test": TEST_DF,
    }

    rows = []
    for split_name, split_df in split_frames.items():
        X = _feature_frame(split_df)
        split_metric_by_tau = []

        for tau in TAUS:
            y_true = _make_label(split_df, tau).to_numpy()
            p_hat = _predict_proba(MODELS[tau]["model"], X)
            split_metric_by_tau.append(_compute_binary_metrics(y_true, p_hat))

        averaged = {
            metric: float(np.mean([m[metric] for m in split_metric_by_tau]))
            for metric in ["accuracy", "precision", "recall", "log_loss"]
        }
        averaged["split"] = split_name
        rows.append(averaged)

    result = pd.DataFrame(rows, columns=["split", "accuracy", "precision", "recall", "log_loss"])
    return result



# Optional convenience: save full prediction table

def build_task3_results_csv() -> None:
    """Creates task3_results.csv in the required format."""
    results = compute_metrics().copy()
    out_path = Path(__file__).with_name("task3_results.csv")
    results.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(results)



# Main

if __name__ == "__main__":
    train_all_models()
    build_task3_results_csv()
