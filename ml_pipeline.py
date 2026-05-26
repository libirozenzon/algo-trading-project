"""
ML Pipeline: Train and evaluate Random Forest and XGBoost models for arbitrage prediction.

Uses TimeSeriesSplit cross-validation to respect chronological ordering
and reports classification metrics plus feature importances.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

PARQUET_INPUT = "training_data.parquet"

# Features used for modelling (all numeric, no leakage columns)
FEATURE_COLS = [
    "reserve0",
    "reserve1",
    "uniswap_price",
    "base_fee_gwei",
    "chainlink_price",
    "delta_reserve0",
    "delta_reserve1",
    "price_impact_pct",
    "arb_gap",
    "arb_gap_pct",
    "rolling_mean_abs_dr0_5",
    "rolling_mean_abs_dr1_5",
    "rolling_std_price_5",
    "rolling_mean_abs_dr0_20",
    "rolling_mean_abs_dr1_20",
    "rolling_std_price_20",
    "est_tx_cost_usd",
    "uniswap_fee_cost",
    "total_cost",
]

TARGET_COL = "is_profitable"
N_SPLITS = 5


def load_data(path: str = PARQUET_INPUT) -> pd.DataFrame:
    """Load the parquet file produced by the data pipeline."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{path} not found. Run data_pipeline.build_dataset() first."
        )
    df = pd.read_parquet(p, engine="pyarrow")
    logger.info("Loaded %d rows × %d cols from %s", *df.shape, path)
    return df


def prepare_features(df: pd.DataFrame):
    """Extract X, y arrays and validate columns exist."""
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Replace infinities and fill remaining NaNs with 0
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = y.fillna(0).astype(int)

    logger.info("Features shape: %s – Target balance: %s", X.shape, y.value_counts().to_dict())
    return X, y


# ── Model Definitions ────────────────────────────────────────────────────────
def _make_rf(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _make_xgb(seed: int = 42, scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )


# ── Evaluation ────────────────────────────────────────────────────────────────
def _evaluate_fold(y_true, y_pred, fold: int, model_name: str) -> dict:
    metrics = {
        "model": model_name,
        "fold": fold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, model_name: str) -> pd.DataFrame:
    """Run TimeSeriesSplit CV and collect per-fold metrics."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    scaler = StandardScaler()
    fold_metrics = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Scale features
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        # Clone the model for each fold to avoid state leakage
        from sklearn.base import clone

        fold_model = clone(model)
        fold_model.fit(X_train_sc, y_train)
        y_pred = fold_model.predict(X_test_sc)

        metrics = _evaluate_fold(y_test, y_pred, fold_idx, model_name)
        fold_metrics.append(metrics)
        logger.info(
            "[%s] Fold %d – Acc %.4f | Prec %.4f | Rec %.4f | F1 %.4f",
            model_name, fold_idx,
            metrics["accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"],
        )

    return pd.DataFrame(fold_metrics)


def print_summary(results: pd.DataFrame):
    """Print aggregated CV results per model."""
    summary = (
        results
        .groupby("model")[["accuracy", "precision", "recall", "f1"]]
        .agg(["mean", "std"])
    )
    print("\n" + "=" * 72)
    print("Cross-Validation Summary (TimeSeriesSplit, k={})".format(N_SPLITS))
    print("=" * 72)
    for model_name in summary.index:
        row = summary.loc[model_name]
        print(f"\n── {model_name} ──")
        for metric in ["accuracy", "precision", "recall", "f1"]:
            mean_val = row[(metric, "mean")]
            std_val = row[(metric, "std")]
            print(f"  {metric:<12s}: {mean_val:.4f} ± {std_val:.4f}")
    print("=" * 72)


def print_feature_importances(model, feature_names: list, model_name: str, top_n: int = 10):
    """Print the top-N feature importances from a fitted tree model."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    print(f"\n── Top {top_n} Features ({model_name}) ──")
    for rank, idx in enumerate(indices, start=1):
        print(f"  {rank:>2d}. {feature_names[idx]:<35s} {importances[idx]:.4f}")


# ── Final Train (Full Data) ──────────────────────────────────────────────────
def train_final_models(X: pd.DataFrame, y: pd.Series) -> dict:
    """Train both models on the full dataset for inspection / export."""
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    neg, pos = (y == 0).sum(), (y == 1).sum()
    spw = neg / pos if pos > 0 else 1.0

    models = {
        "RandomForest": _make_rf(),
        "XGBoost": _make_xgb(scale_pos_weight=spw),
    }

    fitted = {}
    for name, model in models.items():
        logger.info("Training %s on full dataset …", name)
        model.fit(X_sc, y)
        fitted[name] = model
        print_feature_importances(model, list(X.columns), name)

    return fitted


# ── Entry Point ───────────────────────────────────────────────────────────────
def run_ml_pipeline(parquet_path: str = PARQUET_INPUT):
    """Load data, cross-validate both models, then train final models."""
    df = load_data(parquet_path)
    X, y = prepare_features(df)

    neg, pos = (y == 0).sum(), (y == 1).sum()
    spw = neg / pos if pos > 0 else 1.0

    # ── Cross-validation ──
    all_results = []

    rf = _make_rf()
    rf_results = cross_validate_model(rf, X, y, "RandomForest")
    all_results.append(rf_results)

    xgb = _make_xgb(scale_pos_weight=spw)
    xgb_results = cross_validate_model(xgb, X, y, "XGBoost")
    all_results.append(xgb_results)

    results = pd.concat(all_results, ignore_index=True)
    print_summary(results)

    # ── Final models on full data ──
    fitted = train_final_models(X, y)

    # ── Classification report on last fold for each model ──
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    *_, (train_idx, test_idx) = tscv.split(X)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X.iloc[train_idx])
    X_test_sc = scaler.transform(X.iloc[test_idx])
    y_test = y.iloc[test_idx]

    for name, model in fitted.items():
        from sklearn.base import clone

        eval_model = clone(model)
        eval_model.fit(X_train_sc, y.iloc[train_idx])
        y_pred = eval_model.predict(X_test_sc)
        print(f"\n── Classification Report – {name} (last fold) ──")
        print(classification_report(y_test, y_pred, zero_division=0))

    return fitted, results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    )
    run_ml_pipeline()
