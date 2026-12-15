"""Project paths, resolved from this file so scripts work from any directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"

STOCK_PRICES = RAW_DIR / "stock_prices.csv"
DAILY_RETURNS = PROCESSED_DIR / "daily_returns.csv"
CORRELATION_MATRIX = PROCESSED_DIR / "correlation_matrix.csv"
BUBBLE_SCORES = PROCESSED_DIR / "bubble_scores.csv"

ML_FEATURES = PROCESSED_DIR / "ml_features.csv"
ML_PREDICTIONS = PROCESSED_DIR / "ml_predictions.csv"
ML_METRICS = PROCESSED_DIR / "ml_metrics.json"
ML_IMPORTANCE = PROCESSED_DIR / "ml_feature_importance.csv"
REGIMES = PROCESSED_DIR / "market_regimes.csv"


def save_figure(fig, name):
    """Save a matplotlib figure to figures/<name>.png and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"Saved figure to {out}")
    return out
