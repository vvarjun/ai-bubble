"""Feature engineering for the ML models.

Every feature on date t uses only prices up to and including t.
The target looks forward (t+1 .. t+HORIZON) and is only ever used as a label.

Built from raw prices rather than daily_returns.csv: that file starts in
Sept 2023 (ARM's listing), while these tickers go back to 2020.
"""
import warnings

import numpy as np
import pandas as pd

# numpy's Accelerate backend on macOS emits spurious "divide by zero /
# overflow / invalid value encountered in matmul" warnings from sklearn
# internals even when every result is finite. Silence only those.
warnings.filterwarnings(
    "ignore", message=r".*encountered in matmul", category=RuntimeWarning
)

from paths import STOCK_PRICES, ML_FEATURES

# Tickers with full history since 2020 (ARM and PLTR listed later).
UNIVERSE = ["NVDA", "AMD", "AVGO", "TSM", "MSFT", "SMH", "SOXX", "QQQ", "SPY"]
SEMIS = ["NVDA", "AMD", "AVGO", "TSM"]

HORIZON = 20             # trading days ahead the target looks
DRAWDOWN_THRESHOLD = -0.10  # "stress event": SMH falls 10% below today's close


def _avg_pairwise_corr(returns, window):
    """Mean off-diagonal correlation of the columns over a rolling window."""
    corr = returns.rolling(window).corr()
    n = returns.shape[1]
    out = corr.groupby(level=0).apply(
        lambda m: (m.values.sum() - n) / (n * n - n) if m.notna().all().all() else np.nan
    )
    return out


def _absorption_ratio(returns, window, n_components=1):
    """Share of total variance explained by the top principal component(s).

    A standard systemic-risk measure: high values mean assets move as one.
    """
    values = returns.values
    out = np.full(len(returns), np.nan)
    for i in range(window - 1, len(returns)):
        block = values[i - window + 1:i + 1]
        eig = np.linalg.eigvalsh(np.cov(block, rowvar=False))
        out[i] = eig[-n_components:].sum() / eig.sum()
    return pd.Series(out, index=returns.index)


def forward_max_drawdown(prices, horizon):
    """Worst close over the next `horizon` days relative to today's close."""
    future_min = prices[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1)
    return future_min / prices - 1


def build_features(prices=None):
    if prices is None:
        prices = pd.read_csv(STOCK_PRICES, index_col="Date", parse_dates=True)
    prices = prices[UNIVERSE].dropna()
    returns = prices.pct_change()
    log_ret = np.log(prices).diff()

    f = pd.DataFrame(index=prices.index)

    # --- Synchronization / contagion ---
    f["corr_nvda_amd_30"] = returns["NVDA"].rolling(30).corr(returns["AMD"])
    f["corr_smh_soxx_30"] = returns["SMH"].rolling(30).corr(returns["SOXX"])
    f["corr_nvda_smh_30"] = returns["NVDA"].rolling(30).corr(returns["SMH"])
    f["corr_smh_spy_60"] = returns["SMH"].rolling(60).corr(returns["SPY"])
    f["semis_avg_corr_30"] = _avg_pairwise_corr(returns[SEMIS], 30)
    f["absorption_ratio_60"] = _absorption_ratio(returns.dropna(), 60).reindex(f.index)
    f["absorption_change_20"] = f["absorption_ratio_60"].diff(20)

    # --- Momentum / speculative strength ---
    for d in (5, 20, 60):
        f[f"nvda_ret_{d}"] = log_ret["NVDA"].rolling(d).sum()
    for d in (20, 60):
        f[f"smh_ret_{d}"] = log_ret["SMH"].rolling(d).sum()
    f["smh_vs_spy_60"] = f["smh_ret_60"] - log_ret["SPY"].rolling(60).sum()
    f["smh_dist_ma200"] = prices["SMH"] / prices["SMH"].rolling(200).mean() - 1
    f["nvda_dist_ma50"] = prices["NVDA"] / prices["NVDA"].rolling(50).mean() - 1

    # --- Volatility / fragility ---
    f["smh_vol_20"] = returns["SMH"].rolling(20).std() * np.sqrt(252)
    f["smh_vol_ratio"] = f["smh_vol_20"] / (returns["SMH"].rolling(60).std() * np.sqrt(252))
    cov = returns["SMH"].rolling(60).cov(returns["SPY"])
    f["smh_beta_spy_60"] = cov / returns["SPY"].rolling(60).var()

    # --- Target (forward-looking, label only) ---
    fwd_dd = forward_max_drawdown(prices["SMH"], HORIZON)
    f["fwd_max_drawdown"] = fwd_dd
    f["target"] = (fwd_dd <= DRAWDOWN_THRESHOLD).astype(float)
    f.loc[fwd_dd.isna(), "target"] = np.nan  # last HORIZON days: unknown yet

    f["smh_close"] = prices["SMH"]

    feature_cols = feature_columns(f)
    f = f.dropna(subset=feature_cols)
    return f


def feature_columns(df):
    return [c for c in df.columns if c not in ("fwd_max_drawdown", "target", "smh_close")]


def save_features():
    f = build_features()
    ML_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(ML_FEATURES)
    labelled = f["target"].dropna()
    print(f"Saved {len(f)} rows x {len(feature_columns(f))} features to {ML_FEATURES}")
    print(f"Range {f.index.min().date()} .. {f.index.max().date()}; "
          f"labelled rows {len(labelled)}, stress-event rate {labelled.mean():.1%}")
    return f


if __name__ == "__main__":
    save_features()
