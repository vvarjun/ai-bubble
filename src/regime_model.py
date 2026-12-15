"""Unsupervised model: market regimes for AI semiconductors.

A Gaussian mixture is fitted to four standardized features that describe
synchronization (average semis correlation, absorption ratio), volatility
and momentum. Each day gets the most likely regime.

This is descriptive: the mixture is fitted on the full history, so regime
labels for past days use the whole sample. Use the walk-forward drawdown
model, not these labels, to judge what was knowable at the time.
"""
import joblib
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from features import build_features
from paths import MODELS_DIR, REGIMES

REGIME_FEATURES = ["semis_avg_corr_30", "absorption_ratio_60", "smh_vol_20", "smh_ret_60"]
N_REGIMES = 3
RANDOM_STATE = 42
# Average 60-day SMH log return beyond which a regime counts as a rally/selloff.
TREND_BAND = 0.05


def name_regimes(profile):
    """Turn cluster ids into readable names from their average features."""
    def direction(ret_60):
        if ret_60 <= -TREND_BAND:
            return "selloff"
        if ret_60 >= TREND_BAND:
            return "rally"
        return "chop"

    names = {}
    calm = profile["smh_vol_20"].idxmin()
    names[calm] = "Calm / dispersed"

    # The other regimes: the more synchronized one vs the other (more
    # volatility-driven) one, each labelled by its average 60-day SMH trend.
    rest = profile.drop(index=calm)
    sync_score = rest["semis_avg_corr_30"].rank() + rest["absorption_ratio_60"].rank()
    most_sync = sync_score.idxmax()
    for cid, row in rest.iterrows():
        kind = "Synchronized" if cid == most_sync else "High-volatility"
        names[cid] = f"{kind} {direction(row['smh_ret_60'])}"
    return names


def fit_regimes():
    df = build_features()
    X = df[REGIME_FEATURES]

    scaler = StandardScaler().fit(X)
    gmm = GaussianMixture(
        n_components=N_REGIMES, covariance_type="full",
        n_init=10, random_state=RANDOM_STATE,
    ).fit(scaler.transform(X))

    cluster = pd.Series(gmm.predict(scaler.transform(X)), index=df.index)
    proba = gmm.predict_proba(scaler.transform(X))

    profile = X.groupby(cluster).mean()
    names = name_regimes(profile)

    out = pd.DataFrame(index=df.index)
    out["regime"] = cluster.map(names)
    out["regime_confidence"] = proba.max(axis=1)
    out[REGIME_FEATURES] = X
    out["smh_close"] = df["smh_close"]
    out["fwd_stress_event"] = df["target"]
    out.index.name = "Date"

    REGIMES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(REGIMES)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "gmm": gmm, "names": names, "features": REGIME_FEATURES},
                MODELS_DIR / "regime_gmm.joblib")

    summary = out.groupby("regime").agg(
        days=("regime", "size"),
        **{f: (f, "mean") for f in REGIME_FEATURES},
        next_20d_stress_rate=("fwd_stress_event", "mean"),
    )
    print(f"Saved regimes to {REGIMES}")
    print(summary.round(3).to_string())
    print(f"\nCurrent regime ({out.index[-1].date()}): {out['regime'].iloc[-1]} "
          f"(confidence {out['regime_confidence'].iloc[-1]:.0%})")
    return out


if __name__ == "__main__":
    fit_regimes()
