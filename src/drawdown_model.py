"""Supervised model: probability of an AI-semiconductor stress event.

Target: SMH (semiconductor ETF) falls at least 10% below today's close at
some point in the next 20 trading days.

Validation is walk-forward: train on the past only, predict the next quarter,
roll forward. Training rows whose 20-day label window reaches into the test
period are purged, so no future information leaks into any prediction.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import HORIZON, build_features, feature_columns
from paths import ML_IMPORTANCE, ML_METRICS, ML_PREDICTIONS, MODELS_DIR

MIN_TRAIN = 504   # ~2 years of trading days before the first prediction
STEP = 63         # retrain every quarter
RANDOM_STATE = 42


def make_models():
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def walk_forward(df, cols):
    labelled = df.dropna(subset=["target"])
    X, y = labelled[cols], labelled["target"].astype(int)
    preds, importances = [], []

    for start in range(MIN_TRAIN, len(labelled), STEP):
        end = min(start + STEP, len(labelled))
        train_end = start - HORIZON  # purge: labels must resolve before the test period
        X_tr, y_tr = X.iloc[:train_end], y.iloc[:train_end]
        X_te, y_te = X.iloc[start:end], y.iloc[start:end]

        fold = pd.DataFrame(index=X_te.index)
        fold["p_baseline"] = y_tr.mean()
        for name, model in make_models().items():
            model.fit(X_tr, y_tr)
            fold[f"p_{name}"] = model.predict_proba(X_te)[:, 1]
            if name == "gradient_boosting" and y_te.nunique() == 2:
                pi = permutation_importance(
                    model, X_te, y_te, scoring="roc_auc",
                    n_repeats=5, random_state=RANDOM_STATE,
                )
                importances.append(pd.Series(pi.importances_mean, index=cols))
        preds.append(fold)

    preds = pd.concat(preds)
    preds["target"] = y.loc[preds.index]
    preds["fwd_max_drawdown"] = labelled.loc[preds.index, "fwd_max_drawdown"]
    preds["split"] = "walk_forward"
    importance = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    return preds, importance


def score(preds):
    y = preds["target"]
    base_brier = brier_score_loss(y, preds["p_baseline"])
    metrics = {}
    for col in [c for c in preds.columns if c.startswith("p_")]:
        p = preds[col]
        top = p >= p.quantile(0.8)
        brier = brier_score_loss(y, p)
        metrics[col[2:]] = {
            "roc_auc": roc_auc_score(y, p) if p.nunique() > 1 else 0.5,
            "pr_auc": average_precision_score(y, p),
            "brier": brier,
            "brier_skill_vs_baseline": 1 - brier / base_brier,
            "event_rate_in_top_20pct": float(y[top].mean()),
        }
    return metrics


def train_drawdown_model():
    df = build_features()
    cols = feature_columns(df)

    preds, importance = walk_forward(df, cols)
    metrics = score(preds)

    # Final models on all labelled history, applied to the latest days
    # whose outcome is not known yet.
    labelled = df.dropna(subset=["target"])
    live = df[df["target"].isna()]
    live_preds = pd.DataFrame(index=live.index)
    live_preds["p_baseline"] = labelled["target"].mean()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in make_models().items():
        model.fit(labelled[cols], labelled["target"].astype(int))
        live_preds[f"p_{name}"] = model.predict_proba(live[cols])[:, 1]
        joblib.dump({"model": model, "features": cols}, MODELS_DIR / f"drawdown_{name}.joblib")
    live_preds["split"] = "live"

    ml_models = [m for m in metrics if m != "baseline"]
    best = min(ml_models, key=lambda m: metrics[m]["brier"])

    out = pd.concat([preds, live_preds]).sort_index()
    out.index.name = "Date"
    out.to_csv(ML_PREDICTIONS)
    importance.rename("permutation_importance_auc").to_csv(ML_IMPORTANCE, index_label="feature")

    summary = {
        "target": f"SMH max drawdown <= -10% within {HORIZON} trading days",
        "validation": f"walk-forward, min_train={MIN_TRAIN}, step={STEP}, purge={HORIZON}",
        "n_oos_predictions": int(len(preds)),
        "oos_period": [str(preds.index.min().date()), str(preds.index.max().date())],
        "oos_event_rate": float(preds["target"].mean()),
        "best_model": best,
        "latest_date": str(df.index.max().date()),
        "latest_probability": {c[2:]: float(live_preds[c].iloc[-1]) for c in live_preds if c.startswith("p_")},
        "metrics": metrics,
    }
    ML_METRICS.write_text(json.dumps(summary, indent=2))

    print(f"Walk-forward out-of-sample: {len(preds)} days, {summary['oos_period'][0]} .. {summary['oos_period'][1]}")
    print(pd.DataFrame(metrics).T.round(3).to_string())
    print(f"\nBest model by Brier score: {best}")
    print(f"Stress-event probability on {summary['latest_date']}: "
          f"{summary['latest_probability'][best]:.1%}")
    print("\nTop features (permutation importance, gradient boosting):")
    print(importance.head(8).round(4).to_string())
    return summary


if __name__ == "__main__":
    train_drawdown_model()
